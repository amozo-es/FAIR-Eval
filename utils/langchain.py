from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from openai.lib._parsing._completions import LengthFinishReasonError

def load_model(host, model, apikey, json_schema = None, **kwargs):
    llm = ChatOpenAI(
        base_url=host,
        model=model,
        api_key=apikey,
        max_tokens=15000,
        **kwargs
    )
    if json_schema:
        # Set the model to use structured output with the provided JSON schema
        llm.with_structured_output(json_schema, method="json_schema")
    return llm

def generate_response(prompt, system_prompt, model):    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt)
    ])

    try:
        # Invoke the model with the prompt
        response = model.invoke(prompt.format_messages())
    except LengthFinishReasonError as e:
        response = None
    except Exception as e:
        print(f"Error generating response: {e}")
        response = None
    return response