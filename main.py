"""
FastAPI Backend for Image Upload and Vector Search
Implements the complete workflow:
1. User uploads image
2. Store in Azure Blob Storage
3. Generate embedding using Azure OpenAI Vision
4. Index in Azure AI Search
5. Search for similar images
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uuid
from typing import List, Dict
import config
from embeddings_search import blob_manager, embeddings_manager, search_manager

# Initialize FastAPI app
app = FastAPI(
    title="Image Upload & Vector Search API",
    description="Upload images and search for similar images using vector embeddings"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store embeddings and metadata in memory for search functionality
# In production, this should be stored in a database
embeddings_store: Dict[str, List[float]] = {}
image_metadata_store: Dict[str, Dict] = {}  # Store image metadata (blob_url, file_name, etc.)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Image Upload & Vector Search API"
    }


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload an image and generate vector embedding
    
    Flow:
    1. Validate file
    2. Store in Azure Blob Storage
    3. Generate embedding using Azure OpenAI Vision
    4. Index in Azure AI Search
    
    Returns: Image metadata and search results
    """
    try:
        # Validate file extension
        file_extension = file.filename.split(".")[-1].lower()
        if file_extension not in config.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"File type not allowed. Allowed types: {', '.join(config.ALLOWED_EXTENSIONS)}"
            )
        
        # Read file data
        file_data = await file.read()
        
        # Validate file size
        if len(file_data) > config.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"File size exceeds maximum allowed size of {config.MAX_FILE_SIZE / (1024*1024)}MB"
            )
        
        # Generate unique image ID
        image_id = str(uuid.uuid4())
        blob_file_name = f"{image_id}_{file.filename}"
        
        print(f"📤 Uploading image to Azure Blob Storage: {blob_file_name}")
        # Step 1: Upload to Azure Blob Storage
        blob_url = blob_manager.upload_image(file_data, blob_file_name)
        
        print(f"🔗 Image uploaded: {blob_url}")
        print(f"🤖 Analyzing image with Azure OpenAI Vision...")
        # Step 2: Analyze image using Vision to understand content
        image_description = embeddings_manager.analyze_image(blob_url)
        
        print(f"✅ Image analyzed")
        print(f"📊 Generating embedding from image description...")
        # Step 3: Generate embedding from the Vision analysis
        embedding = embeddings_manager.generate_embedding(image_description)
        
        print(f"✅ Embedding generated (dimension: {len(embedding)})")
        print(f"📚 Indexing in Azure AI Search...")
        # Step 4: Index in Azure AI Search with the embedding
        search_manager.index_image(
            image_id=image_id,
            file_name=blob_file_name,
            blob_url=blob_url,
            embedding=embedding,
            metadata={"original_filename": file.filename}
        )
        
        # Store embedding and metadata for later search
        embeddings_store[image_id] = embedding
        image_metadata_store[image_id] = {
            "blob_url": blob_url,
            "file_name": blob_file_name,
            "original_filename": file.filename
        }
        
        print(f"🔍 Searching for similar images...")
        # Step 5: Search for similar images using the embedding
        similar_images = search_manager.search_similar_images(embedding, k=10)
        
        return {
            "status": "success",
            "image_id": image_id,
            "file_name": blob_file_name,
            "blob_url": blob_url,
            "embedding_dimension": len(embedding),
            "similar_images": similar_images,
            "message": "Image uploaded and indexed successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.post("/search")
async def search_similar_images(image_id: str):
    """
    Search for images similar to a previously uploaded image
    
    Args:
        image_id: The ID of the image to find similar matches for
    
    Returns: Top 10 similar images
    """
    try:
        # First try to get embedding from in-memory store (current session)
        if image_id in embeddings_store:
            embedding = embeddings_store[image_id]
        else:
            # If not in memory, try to retrieve from Azure AI Search
            # Search for the image document by ID to verify it exists
            try:
                result = search_manager.search_client.search(
                    search_text="*",
                    filter=f"id eq '{image_id}'",
                    top=1,
                    select=["id"]
                )
                
                results_list = list(result)
                if not results_list:
                    # Get list of available images for better error message
                    available_images = search_manager.get_available_image_ids()
                    raise HTTPException(
                        status_code=404,
                        detail=f"Image with ID '{image_id}' not found in the index. Available images: {available_images[:5] if available_images else 'None uploaded yet'}"
                    )
                
                # If image exists but embedding is not in memory, we can't search without it
                # This would require the index to store embeddings, which it does
                raise HTTPException(
                    status_code=400,
                    detail=f"Image with ID '{image_id}' is in the index but embedding is not available. Please upload the image again to search."
                )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Error retrieving image: {str(e)}"
                )
        
        print(f"🔍 Searching for images similar to {image_id}...")
        # Search for similar images using the embedding
        similar_images = search_manager.search_similar_images(embedding, k=10)
        
        return {
            "status": "success",
            "image_id": image_id,
            "similar_images": similar_images,
            "message": "Similar images found successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error searching images: {str(e)}"
        )


@app.get("/list-images")
async def list_uploaded_images():
    """
    List all uploaded images in the Azure AI Search index
    Returns image IDs and file names
    """
    try:
        available_images = search_manager.get_available_images()
        
        return {
            "status": "success",
            "total_images": len(available_images),
            "images": available_images,
            "message": "Available images retrieved successfully"
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error listing images: {str(e)}"
        )


@app.post("/upload-multiple")
async def upload_multiple_images(files: List[UploadFile] = File(...)):
    """
    Upload multiple images, store them, and find similar images
    
    Flow:
    1. Validate all files
    2. Store all in Azure Blob Storage
    3. Generate embeddings for all
    4. Index all in Azure AI Search
    5. Search for similar images for each uploaded image
    
    Returns: List of uploaded images with their similar matches
    """
    try:
        if not files:
            raise HTTPException(
                status_code=400,
                detail="No files provided"
            )
        
        # Validate all files first
        for file in files:
            file_extension = file.filename.split(".")[-1].lower()
            if file_extension not in config.ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"File type not allowed: {file.filename}. Allowed types: {', '.join(config.ALLOWED_EXTENSIONS)}"
                )
        
        uploaded_results = []
        
        # Process each file
        for file in files:
            try:
                print(f"\n📤 Processing: {file.filename}")
                
                # Read file data
                file_data = await file.read()
                
                # Validate file size
                if len(file_data) > config.MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File {file.filename} exceeds maximum size of {config.MAX_FILE_SIZE / (1024*1024)}MB"
                    )
                
                # Generate unique image ID
                image_id = str(uuid.uuid4())
                blob_file_name = f"{image_id}_{file.filename}"
                
                print(f"📤 Uploading to Azure Blob Storage: {blob_file_name}")
                # Step 1: Upload to Azure Blob Storage
                blob_url = blob_manager.upload_image(file_data, blob_file_name)
                
                print(f"🔗 Image uploaded: {blob_url}")
                print(f"🤖 Analyzing image with Azure OpenAI Vision...")
                # Step 2: Analyze image using Vision
                image_description = embeddings_manager.analyze_image(blob_url)
                
                print(f"✅ Image analyzed")
                print(f"📊 Generating embedding...")
                # Step 3: Generate embedding from description
                embedding = embeddings_manager.generate_embedding(image_description)
                
                print(f"✅ Embedding generated (dimension: {len(embedding)})")
                print(f"📚 Indexing in Azure AI Search...")
                # Step 3: Index in Azure AI Search
                search_manager.index_image(
                    image_id=image_id,
                    file_name=blob_file_name,
                    blob_url=blob_url,
                    embedding=embedding,
                    metadata={"original_filename": file.filename}
                )
                
                # Store embedding and metadata for later search
                embeddings_store[image_id] = embedding
                image_metadata_store[image_id] = {
                    "blob_url": blob_url,
                    "file_name": blob_file_name,
                    "original_filename": file.filename
                }
                
                print(f"🔍 Searching for similar images...")
                # Step 4: Search for similar images
                # Results already include blob_url and file_name from Azure AI Search
                similar_images = search_manager.search_similar_images(embedding, k=10)
                
                uploaded_results.append({
                    "image_id": image_id,
                    "file_name": blob_file_name,
                    "blob_url": blob_url,
                    "embedding_dimension": len(embedding),
                    "similar_images": similar_images,
                    "status": "success"
                })
                
            except Exception as e:
                uploaded_results.append({
                    "file_name": file.filename,
                    "status": "error",
                    "error": str(e)
                })
        
        return {
            "status": "success",
            "total_uploaded": len([r for r in uploaded_results if r["status"] == "success"]),
            "total_errors": len([r for r in uploaded_results if r["status"] == "error"]),
            "uploaded_results": uploaded_results,
            "message": "Multiple images uploaded and indexed successfully"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing images: {str(e)}"
        )


@app.get("/")
async def root():
    """Root endpoint with API documentation"""
    return {
        "name": "Image Upload & Vector Search API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "upload": "POST /upload - Upload single image and get similar images",
            "upload_multiple": "POST /upload-multiple - Upload multiple images and get similar images for each",
            "search": "POST /search?image_id=<id> - Search for similar images",
            "list_images": "GET /list-images - List all uploaded images"
        },
        "features": [
            "Single and batch image upload",
            "Azure Blob Storage integration",
            "Azure OpenAI embeddings",
            "Azure AI Search vector similarity",
            "List all uploaded images"
        ]
    }



if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Image Upload & Vector Search API...")
    print("📖 API Documentation available at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
