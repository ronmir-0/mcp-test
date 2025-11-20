import json
import os
import boto3
from fastapi import FastAPI
from mangum import Mangum

# Initialize AWS client
bedrock_agent = boto3.client('bedrock-agent-runtime')

app = FastAPI()

# Configure your knowledge base ID from environment variable
KNOWLEDGE_BASE_ID = os.environ.get('KNOWLEDGE_BASE_ID')

@app.post("/mcp/query")
def query_knowledge_base(query: dict):
    """Query the Bedrock knowledge base with a question."""
    try:
        response = bedrock_agent.retrieve_and_generate(
            input={'text': query['text']},
            retrieveAndGenerateConfiguration={
                'type': 'KNOWLEDGE_BASE',
                'knowledgeBaseConfiguration': {
                    'knowledgeBaseId': KNOWLEDGE_BASE_ID,
                    'modelArn': 'arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-sonnet-20240229-v1:0'
                }
            }
        )
        return {"result": response['output']['text']}
    except Exception as e:
        return {"error": f"Error querying knowledge base: {str(e)}"}

@app.post("/mcp/retrieve")
def retrieve_documents(query: dict):
    """Retrieve relevant documents from the knowledge base without generation."""
    try:
        max_results = query.get('max_results', 5)
        response = bedrock_agent.retrieve(
            knowledgeBaseId=KNOWLEDGE_BASE_ID,
            retrievalQuery={'text': query['text']},
            retrievalConfiguration={
                'vectorSearchConfiguration': {
                    'numberOfResults': max_results
                }
            }
        )
        
        results = []
        for result in response['retrievalResults']:
            results.append({
                'content': result['content']['text'],
                'score': result['score'],
                'location': result.get('location', {}).get('s3Location', {}).get('uri', 'Unknown')
            })
        
        return {"results": results}
    except Exception as e:
        return {"error": f"Error retrieving documents: {str(e)}"}

@app.get("/")
def root():
    return {"message": "Bedrock Knowledge Base MCP Server", "mcp_endpoint": "/mcp"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

# Lambda handler
handler = Mangum(app)

def lambda_handler(event, context):
    return handler(event, context)