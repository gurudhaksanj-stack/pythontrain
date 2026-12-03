System Architecture Diagram

flowchart TD
    A[Customer / User] --> B[HTML Frontend UI]

    B --> C[FastAPI Backend]

    C --> D[Document Q&A]
    C --> E[CRM Tool]
    C --> F[PostgreSQL Order Tool]
    C --> G[Email Draft API]

    D --> H[ChromaDB Vector Store]
    D --> I[Groq LLM]

    E --> J[CRM Database]
    F --> K[PostgreSQL Database]

    G --> I

    I --> C
    C --> B

Components

1. HTML Frontend: User interface.
2. FastAPI: Handles API requests.
3. ChromaDB: Stores and retrieves document embeddings.
4. CRM Tool: Retrieves customer information.
5. PostgreSQL: Stores order information.
6. Groq LLM: Generates AI responses and supports tool calling.
7. Email Draft API: Generates customer email drafts.