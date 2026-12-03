AI-Powered Customer Support Assistant

1. Project Purpose

This project implements an AI-powered customer support assistant using document-based Question Answering, CRM integration, PostgreSQL order information retrieval, and email drafting.

Users can ask questions about company policies, retrieve customer and order information, and generate email drafts through a web interface.

2. Architecture

The application consists of the following components:

- HTML UI: Customer support chat interface.
- FastAPI: Backend API for handling user requests.
- Vector Store (ChromaDB): Stores document embeddings and retrieves relevant information.
- CRM Tool: Retrieves customer information.
- PostgreSQL: Stores customer, order, and order item information.
- Groq API: Provides LLM-powered responses and tool calling.

3. Architecture Diagram

See "architecture.png" for the complete system architecture.

4. Technologies Used

- Python
- FastAPI
- HTML, CSS, JavaScript
- ChromaDB
- Sentence Transformers
- Groq API
- PostgreSQL
- Psycopg2

5. Environment Variables

Create a ".env" file in the W4D4 directory.

Required variables:

GROQ_API_KEY=your_groq_api_key

DB_HOST=localhost
DB_NAME=orders_db
DB_USER=assistant_readonly
DB_PASSWORD=your_database_password
DB_PORT=5432

Never upload API keys or database passwords to GitHub.

6. Setup Steps

1. Install Python.
2. Create and activate a virtual environment.
3. Install the required Python packages.
4. Configure the environment variables.
5. Set up the PostgreSQL database using "setup.sql".
6. Ensure the document ingestion and ChromaDB data are available.

7. How to Run

Start each API in a separate PowerShell terminal.

Email Draft / Chat API

```powershell
cd C:\Users\Admin\Desktop\pythontrain\W4D5\Task1_Email_Draft
python -m uvicorn main:app --reload --port 8000


Document Question Answering API

cd C:\Users\Admin\Desktop\pythontrain\W4D4\Task2_Question_Answering
python -m uvicorn main:app --reload --port 8001

CRM API

cd C:\Users\Admin\Desktop\pythontrain\W4D4\Task3_Mock_CRM_Tool
python -m uvicorn crm_server:app --reload --port 8002

CRM and Tool Integration API

cd W4D4\Task3_Mock_CRM_Tool
python -m uvicorn main:app --reload --port 8001

PostgreSQL Order API

cd C:\Users\Admin\Desktop\pythontrain\W4D4\Task4_PostgreSQL_Order_Database
python -m uvicorn main:app --reload --port 8003

Email Draft API

cd W4D5\Task1_Email_Draft
python -m uvicorn main:app --reload --port 8004

Open "W4D5/Task2_HTML_Frontend/index.html" in a browser.

8. Example Questions

Document Question Answering

- What are the leave policy rules?
- What are the attendance requirements?
- Explain the resignation procedure.

CRM Tool

- Find customer information.
- Retrieve customer details using the CRM integration.

PostgreSQL Order Tool

- What is the status of order 1041?
- Show my recent orders.

Email Draft

- Draft an email about a delayed order.
- Create a formal customer response.

9. Testing

End-to-end scenarios are available in:

"W4D5/Task3_End_to_End_Testing/test_scenarios.py"

Test reports are available in the "reports" directory.

The test scenarios cover document questions, unanswerable questions, CRM integration, order information, and email functionality.

10. Conclusion

The project combines document retrieval, AI-generated responses, external tools, customer information retrieval, PostgreSQL integration, and email drafting into a customer support assistant.