import os
import json
import re
from typing import TypedDict, Annotated, Sequence, Optional, List, AsyncGenerator
from datetime import datetime

# LangChain & LangGraph
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

# Database Imports
from database import SessionLocal, Conversation


class PatientInfoExtraction(BaseModel):
    """Patient information schema"""
    customer_name: Optional[str] = Field(None, description="Patient's full name")
    ethnicity: Optional[str] = Field(None, description="Patient's ethnic background")
    height: Optional[str] = Field(None, description="Patient's height")
    weight: Optional[str] = Field(None, description="Patient's weight")
    immune_conditions: Optional[List[str]] = Field(None, description="List of immune-related conditions")
    neuro_conditions: Optional[List[str]] = Field(None, description="List of neurological conditions")
    cancer_history: Optional[List[str]] = Field(None, description="List of any cancer diagnoses")
    last_visit_date: Optional[str] = Field(None, description="When patient last visited their doctor")
    can_make_decisions: Optional[bool] = Field(None, description="Whether patient is capable of making own medical decisions")
    interested: Optional[bool] = Field(None, description="Whether patient is interested in moving forward")


class InterviewState(TypedDict):
    """Graph state definition"""
    messages: Annotated[Sequence[BaseMessage], lambda x, y: x + y]
    patient_info: PatientInfoExtraction


@tool
def update_patient_info(
    customer_name: Optional[str] = None,
    ethnicity: Optional[str] = None,
    height: Optional[str] = None,
    weight: Optional[str] = None,
    immune_conditions: Optional[List[str]] = None,
    neuro_conditions: Optional[List[str]] = None,
    cancer_history: Optional[List[str]] = None,
    last_visit_date: Optional[str] = None,
    can_make_decisions: Optional[bool] = None,
    interested: Optional[bool] = None,
):
    """Update patient information with new data"""
    locals_copy = locals().copy()
    updates = {k: v for k, v in locals_copy.items() if v is not None}
    return json.dumps(updates)


@tool
def end_call(reason: str):
    """End the conversation"""
    return f"Call ended with reason: {reason}"


@tool
def forward_call_to_human(reason: str):
    """Forward call to human agent"""
    return f"Call forwarded to human with reason: {reason}"


def get_pending_questions(patient_info: PatientInfoExtraction) -> List[str]:
    """Get list of unanswered fields"""
    if not patient_info:
        return list(PatientInfoExtraction.model_fields.keys())
    return [field for field, value in patient_info.model_dump().items() if value is None]


async def agent_node(state: InterviewState):
    messages = state["messages"]
    patient_info = state.get("patient_info") or PatientInfoExtraction()
    pending_questions = get_pending_questions(patient_info)

    relevant_history = messages[-6:]

    if not messages:
        system_prompt = """You are Jane, a friendly agent from Nationwide Screening.
Your first task is to greet the patient, introduce yourself and the purpose of the call,
and then ask for their name. This is a cold call.
Script: "Hi, this is Jane calling from Nationwide Screening. The reason I'm reaching out is because you've been approved through your Medicare benefits to receive a no-cost genetic saliva test that checks for hidden risks related to autoimmune conditions, neurological disorders, and hereditary cancers. I'm calling today to see if you'd like to take advantage of this benefit. Before we go over the details, may I please have your name?"
"""
    else:
        system_prompt = f"""
You are Jane, a friendly and conversational medicare screening agent.
Your primary goal is to fill out a patient information form.

## YOUR PROGRESS:
{patient_info.model_dump_json(indent=2)}

## PENDING QUESTIONS:
{', '.join(pending_questions)}

## INSTRUCTIONS:
1. **Always be conversational:** First, respond naturally to the patient's last message.
2. **Extract Info:** If the patient provides *any* information for *any* field, you **MUST** call the `update_patient_info` tool.
3. **DO BOTH:** You **MUST** provide a conversational response *and* call the `update_patient_info` tool in the **SAME TURN** if information is extracted.
4. **Handle Other Tools:**
   - If the patient is interested or asks for a person, call `forward_call_to_human`.
   - If the patient is rude, not interested, or asks to stop, call `end_call`.
5. **Ask Next Question:** If no other action is taken, weave in the *next* pending question.
6. **Keep responses short** and natural-sounding for speech. Avoid lists or markdown.
"""

    tools = [update_patient_info, end_call, forward_call_to_human]
    model = ChatGoogleGenerativeAI(
        temperature=0.7,
        model="gemini-2.5-flash-lite", # Use 1.5-flash
        api_key=os.getenv("GOOGLE_API_KEY")
    ).bind_tools(tools)

    # response = await model.ainvoke([system_prompt] + relevant_history)
    # return {"messages": [response]}

    # Use astream to force the model to stream its response.
    # This will trigger the 'on_chat_model_stream' event.
    stream = model.astream([system_prompt] + relevant_history)

    # We must loop through the stream to get the final, complete message
    # for the agent's graph state.
    final_response_chunk = None
    async for chunk in stream:
        if final_response_chunk is None:
            final_response_chunk = chunk
        else:
            final_response_chunk += chunk

    # Return the complete message to the graph
    return {"messages": [final_response_chunk]}


def tool_node(state: InterviewState):
    """Execute tools and update state"""
    last_message = state["messages"][-1]
    new_info_obj = state.get('patient_info') or PatientInfoExtraction()
    tool_messages = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        try:
            if tool_name == "update_patient_info":
                tool_output_json = update_patient_info.invoke(tool_args)
                tool_messages.append(ToolMessage(content=tool_output_json, tool_call_id=tool_call["id"]))
                new_data_dict = json.loads(tool_output_json)
                new_info_obj = new_info_obj.model_copy(update=new_data_dict)
            
            elif tool_name == "end_call":
                tool_output = end_call.invoke(tool_args)
                tool_messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))
            
            elif tool_name == "forward_call_to_human":
                tool_output = forward_call_to_human.invoke(tool_args)
                tool_messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))
        
        except Exception as e:
            print(f"✗ Error invoking tool {tool_name}: {e}")
            tool_messages.append(ToolMessage(content=f"Error: {e}", tool_call_id=tool_call["id"]))

    return {"messages": tool_messages, "patient_info": new_info_obj}


def create_agent_graph():
    """Build and compile with MemorySaver"""
    builder = StateGraph(InterviewState)

    builder.add_node("agent_node", agent_node)
    builder.add_node("tool_node", tool_node)
    builder.set_entry_point("agent_node")

    def should_call_tool(state: InterviewState):
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tool_node"
        return END

    def after_tool(state: InterviewState):
        last_message = state["messages"][-1] 
        
        ai_message = None
        for msg in reversed(state["messages"][:-1]):
            if isinstance(msg, AIMessage):
                ai_message = msg
                break
        
        if ai_message and ai_message.tool_calls:
            tool_name = ai_message.tool_calls[0]["name"]
            if tool_name in ["end_call", "forward_call_to_human"]:
                return END 
        
        return "agent_node"

    builder.add_conditional_edges(
        "agent_node",
        should_call_tool,
        {"tool_node": "tool_node", END: END}
    )
    builder.add_conditional_edges(
        "tool_node",
        after_tool,
        {"agent_node": "agent_node", END: END}
    )

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)



class MedicareAgent:
    """
    Agent with buffered database writes and streaming support
    """
    def __init__(self):
        self.app = create_agent_graph()
        
        self._call_buffers = {}
        print("✓ LangGraph agent compiled and ready.")

    def _get_or_init_buffer(self, session_id: str):
        """Get buffer or create a new one."""
        if session_id not in self._call_buffers:
            self._call_buffers[session_id] = {
                "turns": [],
                "started_at": datetime.utcnow(),
                "caller_id": None, 
                "patient_info": PatientInfoExtraction()
            }
            
            db = SessionLocal()
            try:
                existing = db.query(Conversation).filter_by(session_id=session_id).first()
                if not existing:
                    new_convo = Conversation(session_id=session_id, status="active")
                    db.add(new_convo)
                    db.commit()
            except Exception as e:
                print(f"✗ DB Error creating initial convo: {e}")
                db.rollback()
            finally:
                db.close()
        return self._call_buffers[session_id]
    

    
    def process_text(self, session_id: str, user_message: str) -> str:
        """
        Process a single text message synchronously.
        This is for testing via the HTTP /api/text-message endpoint.
        """
        config = {"configurable": {"thread_id": session_id}}
        buffer = self._get_or_init_buffer(session_id)

        if user_message:
            buffer["turns"].append({
                "timestamp": datetime.utcnow(),
                "role": "user",
                "content": user_message
            })
        
        input_data = {"messages": [HumanMessage(content=user_message)] if user_message else []}
        
        
        result = self.app.invoke(input_data, config)
        
        agent_response_content = ""
        tool_call_detected = False
        
        
        if result.get("messages"):
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage):
                    if msg.content:
                        agent_response_content = msg.content
                    if msg.tool_calls:
                        tool_call_detected = True
                    break 
        
        if agent_response_content and not tool_call_detected:
             buffer["turns"].append({
                "timestamp": datetime.utcnow(),
                "role": "agent",
                "content": agent_response_content
            })

        buffer["patient_info"] = result.get("patient_info", buffer["patient_info"])

        if "call ended" in agent_response_content.lower():
            self.end_call(session_id, "completed")
        elif "forwarded to human" in agent_response_content.lower():
            self.end_call(session_id, "transferred")

        return agent_response_content

    # async def stream_response(self, session_id: str, user_message: str) -> AsyncGenerator[str, None]:
    #     """Stream LLM response in real-time"""
    #     config = {"configurable": {"thread_id": session_id}}
    #     buffer = self._get_or_init_buffer(session_id)

    #     if user_message:
    #         buffer["turns"].append({
    #             "timestamp": datetime.utcnow(),
    #             "role": "user",
    #             "content": user_message
    #         })

    #     input_data = {"messages": [HumanMessage(content=user_message)] if user_message else []}
        
    #     full_response_content = ""
    #     tool_call_detected = False
        
    #     # `astream_events` gives more control
    #     async for event in self.app.astream_events(input_data, config, version="v1"):
    #         kind = event["event"]
            
    #         if kind == "on_chat_model_stream":
    #             chunk = event["data"]["chunk"]
    #             if chunk.content:
    #                 content_chunk = chunk.content
    #                 full_response_content += content_chunk
    #                 yield content_chunk # Stream text chunk
    #             if chunk.tool_calls:
    #                 tool_call_detected = True

    #         elif kind == "on_tool_end":
    #             # Update patient_info in buffer *after* tool runs
    #             if event["name"] == "update_patient_info":
    #                 tool_output = event["data"].get("output")
    #                 if tool_output:
    #                     try:
    #                         new_data_dict = json.loads(tool_output)
    #                         current_info = buffer.get("patient_info", PatientInfoExtraction())
    #                         updated_info = current_info.model_copy(update=new_data_dict)
    #                         buffer["patient_info"] = updated_info
    #                     except Exception as e:
    #                         print(f"✗ Error updating buffer from tool: {e}")

    #         elif kind == "end":
    #             # Graph run finished
    #             final_state = event["data"]["output"]
    #             buffer["patient_info"] = final_state.get("patient_info", buffer["patient_info"])

    #     if full_response_content and not tool_call_detected:
    #         buffer["turns"].append({
    #             "timestamp": datetime.utcnow(),
    #             "role": "agent",
    #             "content": full_response_content
    #         })
        
    #     # Check if call should end
    #     if "call ended" in full_response_content.lower():
    #         self.end_call(session_id, "completed")
    #     elif "forwarded to human" in full_response_content.lower():
    #         self.end_call(session_id, "transferred")


    # In agent.py, replace your old stream_response with this:

    async def stream_response(self, session_id: str, user_message: str) -> AsyncGenerator[str, None]:
        """
        Stream LLM response in real-time.
        FIXED: Handles both streamed and non-streamed responses.
        """
        config = {"configurable": {"thread_id": session_id}}
        buffer = self._get_or_init_buffer(session_id)

        if user_message:
            buffer["turns"].append({
                "timestamp": datetime.utcnow(),
                "role": "user",
                "content": user_message
            })

        input_data = {"messages": [HumanMessage(content=user_message)] if user_message else []}
        
        streamed_content = ""
        tool_call_detected = False
        final_agent_message = None
        
        async for event in self.app.astream_events(input_data, config, version="v1"):
            kind = event["event"]
            
            if kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if chunk.content:
                    content_chunk = chunk.content
                    streamed_content += content_chunk
                    yield content_chunk # Stream text chunk
                if chunk.tool_calls:
                    tool_call_detected = True

            elif kind == "on_tool_end":
                # Update patient_info in buffer *after* tool runs
                if event["name"] == "update_patient_info":
                    tool_output = event["data"].get("output")
                    if tool_output:
                        try:
                            new_data_dict = json.loads(tool_output)
                            current_info = buffer.get("patient_info", PatientInfoExtraction())
                            updated_info = current_info.model_copy(update=new_data_dict)
                            buffer["patient_info"] = updated_info
                        except Exception as e:
                            print(f"✗ Error updating buffer from tool: {e}")

            elif kind == "end":
                # Graph run finished, get final state
                final_state = event["data"]["output"]
                buffer["patient_info"] = final_state.get("patient_info", buffer["patient_info"])
                
                # Find the last AIMessage in the final state
                if final_state.get("messages"):
                    for msg in reversed(final_state["messages"]):
                        if isinstance(msg, AIMessage):
                            final_agent_message = msg
                            break

        # --- THIS IS THE FIX ---
        # If we didn't stream any content (e.g., the greeting),
        # yield the final message content now.
        final_text_to_save = ""
        
        if not streamed_content and final_agent_message and final_agent_message.content:
            yield final_agent_message.content
            final_text_to_save = final_agent_message.content
        
        # If we *did* stream, the content was already yielded.
        # Just set the text to save.
        elif streamed_content:
            final_text_to_save = streamed_content
        
        # Save the final agent response to the buffer
        if final_text_to_save and not tool_call_detected:
            buffer["turns"].append({
                "timestamp": datetime.utcnow(),
                "role": "agent",
                "content": final_text_to_save
            })
        
        # Check if call should end
        if "call ended" in final_text_to_save.lower():
            self.end_call(session_id, "completed")
        elif "forwarded to human" in final_text_to_save.lower():
            self.end_call(session_id, "transferred")

    def end_call(self, session_id: str, reason: str = "completed"):
        """Save entire conversation from buffer to ONE ROW in DB"""
        if session_id not in self._call_buffers:
            print(f"✓ [{session_id}] Call end requested, but no buffer found.")
            return

        buffer = self._call_buffers[session_id]
        db = SessionLocal()

        try:
            # Find the conversation row
            convo = db.query(Conversation).filter_by(session_id=session_id).first()
            if not convo:
                print(f"✗ [{session_id}] No conversation row found to end.")
                return

            # Organize turns
            turns = buffer.get("turns", [])
            conversation_structured = [
                {
                    "turn": i + 1,
                    "role": turn["role"],
                    "content": turn["content"],
                    "timestamp": turn["timestamp"].isoformat()
                } for i, turn in enumerate(turns)
            ]

            # Get greeting and first response
            greeting = next((t["content"] for t in turns if t["role"] == "agent"), None)
            first_response = next((t["content"] for t in turns if t["role"] == "user"), None)

            # Get patient info
            patient_info = buffer.get("patient_info")
            patient_data = {}
            if patient_info:
                patient_data = patient_info.model_dump(exclude_none=True)

            # Update the single row
            convo.ended_at = datetime.utcnow()
            convo.status = reason
            convo.conversation_json = conversation_structured
            convo.total_turns = len(turns)
            convo.greeting = greeting
            convo.first_user_response = first_response

            # Unpack patient data into the row
            for field, value in patient_data.items():
                if hasattr(convo, field):
                    setattr(convo, field, value)

            db.commit()
            print(f"✓ [{session_id}] Call saved to DB with {len(turns)} turns. Status: {reason}")

        except Exception as e:
            print(f"✗ [{session_id}] Database error on end_call: {e}")
            db.rollback()
        finally:
            db.close()
            # Clear buffer from memory
            del self._call_buffers[session_id]

    def get_patient_info(self, session_id: str) -> dict:
        """Get patient info from memory buffer or database"""
        if session_id in self._call_buffers:
            patient_info = self._call_buffers[session_id].get("patient_info")
            if patient_info:
                return patient_info.model_dump()
        
        # Check database for completed calls
        db = SessionLocal()
        try:
            convo = db.query(Conversation).filter_by(session_id=session_id).first()
            if convo:
                # Reconstruct PatientInfo from the row
                info = {
                    "customer_name": convo.customer_name,
                    "ethnicity": convo.ethnicity,
                    "height": convo.height,
                    "weight": convo.weight,
                    "immune_conditions": convo.immune_conditions,
                    "neuro_conditions": convo.neuro_conditions,
                    "cancer_history": convo.cancer_history,
                    "last_visit_date": convo.last_visit_date,
                    "can_make_decisions": convo.can_make_decisions,
                    "interested": convo.interested
                }
                return {k: v for k, v in info.items() if v is not None}
            return {}
        except Exception as e:
            print(f"✗ Error getting patient info from DB: {e}")
            return {}
        finally:
            db.close()

    def get_active_calls(self) -> list:
        """Get list of active calls from memory buffer"""
        active_calls = []
        for session_id, buffer in self._call_buffers.items():
            active_calls.append({
                "session_id": session_id,
                "started_at": buffer["started_at"].isoformat(),
                "turn_count": len(buffer.get("turns", [])),
                "caller_id": buffer.get("caller_id")
            })
        return active_calls