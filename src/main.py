from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form, BackgroundTasks
from database import SessionLocal
from models import Base, Users, Documents
import jwt
from database import engine
from fastapi.security import OAuth2PasswordBearer
from fastapi.security import OAuth2PasswordRequestForm
from typing import Annotated
from pydantic import BaseModel
from passlib.context import CryptContext
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from sqlalchemy.orm import Session
import os
import uuid
from ingester import Ingester
from rag import graph

load_dotenv()

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

app = FastAPI()

# Create uploads directory if it doesn't exist
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# File type validation
ALLOWED_EXTENSIONS = {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


class CreateUserSchema(BaseModel):
    username: str
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: str
    user_id: int
    role: str


class QueryRequest(BaseModel):
    question: str
    max_retries: int = 3


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list
    processing_steps: list


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


db_dependency = Annotated[Session, Depends(get_db)]


@app.on_event("startup")
async def startup_event():
    Base.metadata.create_all(bind=engine)


@app.get("/")
async def read_root():
    return {"message": "Hello, World!"}


@app.post("/register", status_code=status.HTTP_201_CREATED)
async def register(db: db_dependency, user: CreateUserSchema):
    hashed_password = get_password_hash(user.password)
    try:
        db_user = Users(
            username=user.username,
            email=user.email,
            password=hashed_password,
            role='user',
            is_active=True)
        db.add(db_user)
        db.commit()
        return {"message": "User registered successfully", "user": db_user}
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="User registration failed")


def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password):
    return pwd_context.hash(password)


def authenticate_user(db: db_dependency, username: str, password: str):
    user = db.query(Users).filter(Users.username == username).first()
    if not user:
        return False
    if not verify_password(password, user.password):
        return False
    return user


def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)], db: db_dependency):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        user_id = payload.get("user_id")
        role = payload.get("role")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username, user_id=user_id, role=role)
    except jwt.InvalidTokenError:
        raise credentials_exception
    user = db.query(Users).filter(
        Users.username == token_data.username).first()
    if user is None:
        raise credentials_exception
    return user


async def get_current_active_user(
    current_user: Annotated[Users, Depends(get_current_user)],
):
    if not current_user.is_active:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user


@app.post("/token")
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: db_dependency,
) -> Token:
    user = authenticate_user(db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username, "user_id": user.id, "role": user.role}, expires_delta=access_token_expires
    )
    return Token(access_token=access_token, token_type="bearer")


@app.get("/users/me")
async def read_users_me(
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    return {"message": "User authenticated successfully", "user": current_user}


async def ingest_document_background(document_id: int, file_path: str):
    """
    Background task to ingest a document into the vector database
    """
    db = SessionLocal()
    try:
        # Update status to processing
        document = db.query(Documents).filter(
            Documents.id == document_id).first()
        if not document:
            print(f"Document {document_id} not found")
            return

        document.ingestion_status = "processing"
        document.updated_at = datetime.now()
        db.commit()

        # Initialize ingester and process document
        ingester = Ingester()

        try:
            # Load and process the document
            docs = ingester.load_documents(file_path)
            doc_splits = ingester.split_documents(docs)
            ingester.add_to_vectorstore(doc_splits)

            # Update status to completed
            document.ingestion_status = "completed"
            document.updated_at = datetime.now()
            document.ingestion_error = None
            db.commit()

            print(f"Successfully ingested document {document_id}: {file_path}")

        except Exception as e:
            # Update status to failed with error message
            document.ingestion_status = "failed"
            document.ingestion_error = str(e)
            document.updated_at = datetime.now()
            db.commit()

            print(f"Failed to ingest document {document_id}: {str(e)}")

    except Exception as e:
        print(
            f"Database error during ingestion of document {document_id}: {str(e)}")
        db.rollback()
    finally:
        db.close()


def validate_file(file: UploadFile) -> None:
    """Validate uploaded file"""
    # Check file extension
    file_extension = os.path.splitext(file.filename)[1].lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File type not allowed. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Check file size (this is approximate, actual size checked during upload)
    if hasattr(file, 'size') and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.1f}MB"
        )


async def save_upload_file(file: UploadFile, user_id: int) -> str:
    """Save uploaded file and return the file path"""
    # Generate unique filename
    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{file_extension}"

    file_path = os.path.join(UPLOAD_DIR, unique_filename)

    # Save file
    try:
        with open(file_path, "wb") as buffer:
            # Read file in chunks to handle large files
            chunk_size = 8192
            while chunk := await file.read(chunk_size):
                # Check total size during upload
                if buffer.tell() > MAX_FILE_SIZE:
                    buffer.close()
                    os.remove(file_path)  # Clean up partial file
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File too large. Maximum size: {MAX_FILE_SIZE / (1024*1024):.1f}MB"
                    )
                buffer.write(chunk)
    except Exception as e:
        # Clean up on error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save file"
        )

    return file_path


@app.post("/documents/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    db: db_dependency,
    current_user: Annotated[Users, Depends(get_current_active_user)],
    title: str = Form(..., description="Document title"),
    file: UploadFile = File(..., description="Document file to upload")
):
    """Upload a document file"""

    # Validate file
    validate_file(file)

    try:
        # Save file
        file_path = await save_upload_file(file, current_user.id)

        # Create document record
        db_document = Documents(
            title=title,
            file_path=file_path,
            user_id=current_user.id
        )
        db.add(db_document)
        db.commit()
        db.refresh(db_document)

        # Trigger background task for document ingestion
        background_tasks.add_task(
            ingest_document_background,
            db_document.id,
            file_path
        )

        return {
            "message": "Document uploaded successfully. Ingestion started in background.",
            "document": {
                "id": db_document.id,
                "title": db_document.title,
                "filename": file.filename,
                "file_path": db_document.file_path,
                "ingestion_status": db_document.ingestion_status,
                "created_at": db_document.created_at,
                "user_id": db_document.user_id
            }
        }

    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        db.rollback()
        # Clean up file if database operation fails
        if 'file_path' in locals() and os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create document record"
        )


@app.get("/documents")
async def get_user_documents(
    db: db_dependency,
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    """Get all documents for the current user"""
    documents = db.query(Documents).filter(
        Documents.user_id == current_user.id).all()
    return {
        "message": "Documents retrieved successfully",
        "documents": [
            {
                "id": doc.id,
                "title": doc.title,
                "file_path": doc.file_path,
                "ingestion_status": doc.ingestion_status,
                "ingestion_error": doc.ingestion_error,
                "created_at": doc.created_at,
                "updated_at": doc.updated_at
            }
            for doc in documents
        ]
    }


@app.get("/documents/{document_id}")
async def get_document(
    document_id: int,
    db: db_dependency,
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    """Get a specific document by ID"""
    document = db.query(Documents).filter(
        Documents.id == document_id,
        Documents.user_id == current_user.id
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )

    return {
        "message": "Document retrieved successfully",
        "document": {
            "id": document.id,
            "title": document.title,
            "file_path": document.file_path,
            "ingestion_status": document.ingestion_status,
            "ingestion_error": document.ingestion_error,
            "created_at": document.created_at,
            "updated_at": document.updated_at
        }
    }


@app.get("/documents/{document_id}/ingestion-status")
async def get_document_ingestion_status(
    document_id: int,
    db: db_dependency,
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    """Get the ingestion status of a specific document"""
    document = db.query(Documents).filter(
        Documents.id == document_id,
        Documents.user_id == current_user.id
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )

    return {
        "message": "Ingestion status retrieved successfully",
        "document_id": document.id,
        "title": document.title,
        "ingestion_status": document.ingestion_status,
        "ingestion_error": document.ingestion_error,
        "updated_at": document.updated_at
    }


@app.delete("/documents/{document_id}")
async def delete_document(
    document_id: int,
    db: db_dependency,
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    """Delete a document"""
    document = db.query(Documents).filter(
        Documents.id == document_id,
        Documents.user_id == current_user.id
    ).first()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )

    try:
        if document.file_path and os.path.exists(document.file_path):
            os.remove(document.file_path)
        db.delete(document)
        db.commit()

        return {"message": "Document deleted successfully"}

    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document"
        )


@app.post("/query", response_model=QueryResponse)
async def query_rag(
    query_request: QueryRequest,
    current_user: Annotated[Users, Depends(get_current_active_user)],
):
    """
    Query the RAG system with a question and get an answer based on uploaded documents
    """
    try:
        # Prepare input for the RAG graph
        graph_input = {
            "question": query_request.question,
            "max_retries": query_request.max_retries
        }

        # Track processing steps and final result
        processing_steps = []
        final_answer = ""
        sources = []

        # Stream through the graph execution
        for event in graph.stream(graph_input, stream_mode="values"):
            processing_steps.append(str(event))

            # Extract the final generation if available
            if "generation" in event and event["generation"]:
                if hasattr(event["generation"], 'content'):
                    final_answer = event["generation"].content
                else:
                    final_answer = str(event["generation"])

            # Extract sources if available
            if "documents" in event and event["documents"]:
                sources = [doc.page_content[:200] + "..." if len(doc.page_content) > 200
                           else doc.page_content for doc in event["documents"]]

        # If no answer was generated, provide a fallback
        if not final_answer:
            final_answer = "I couldn't generate a proper answer based on the available information. Please try rephrasing your question or check if relevant documents have been uploaded and processed."

        return QueryResponse(
            question=query_request.question,
            answer=final_answer,
            sources=sources,
            processing_steps=processing_steps
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed: {str(e)}"
        )
