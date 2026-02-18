# Image Upload & Vector Search - Complete Implementation

## 📋 Overview

This project implements an end-to-end image upload and vector search system using Azure services:

```
User Uploads Image
        ↓
FastAPI Backend (REST API)
        ↓
Azure Blob Storage (store uploaded image)
        ↓
Azure OpenAI Vision (convert image → vector embedding)
        ↓
Azure AI Search (vector similarity search)
        ↓
Return Top 10 Similar Images
        ↓
Frontend displays results
```

## Features

- 📤 Upload images to Azure Blob Storage
- 🧠 Generate vector embeddings using Azure OpenAI Vision
- 🔍 Search for similar images using Azure AI Search
- 💾 Persistent storage and indexing
- 🎨 Beautiful responsive web interface
- ⚡ Real-time search results

## Architecture

```
User Uploads Image
        ↓
FastAPI Backend
        ↓
Azure Blob Storage (store uploaded image)
        ↓
Azure OpenAI Vision (convert image → vector embedding)
        ↓
Azure AI Search (vector search)
        ↓
Return Top 10 Similar Images
        ↓
Frontend displays results
```

## Prerequisites

- Python 3.9+
- Azure account with:
  - Azure Storage Account (Blob Storage)
  - Azure OpenAI resource with vision capability
  - Azure AI Search resource
- pip package manager

## Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd imageupload
   ```

2. **Create a Python virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   
   **Windows:**
   ```bash
   .venv\Scripts\Activate.ps1
   ```
   
   **macOS/Linux:**
   ```bash
   source .venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure Azure credentials**
   
   Create a `.env` file in the project root:
   ```bash
   cp .env.example .env
   ```
   
   Fill in your Azure credentials in the `.env` file:
   ```env
   # Azure Blob Storage Configuration
   AZURE_STORAGE_CONNECTION_STRING=your_storage_connection_string
   AZURE_STORAGE_CONTAINER_NAME=images

   # Azure OpenAI Configuration
   AZURE_OPENAI_API_KEY=your_openai_api_key
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
   AZURE_OPENAI_DEPLOYMENT_NAME=your_deployment_name

   # Azure AI Search Configuration
   AZURE_SEARCH_ENDPOINT=https://your-search-service.search.windows.net/
   AZURE_SEARCH_API_KEY=your_search_api_key
   AZURE_SEARCH_INDEX_NAME=image-embeddings

   # Backend Configuration
   BACKEND_URL=http://localhost:8000
   ```

## Getting Azure Credentials

### Azure Storage Connection String
1. Go to Azure Portal → Storage Accounts
2. Select your storage account
3. Click "Access keys" → Copy the connection string

### Azure OpenAI
1. Go to Azure Portal → OpenAI resources
2. Get your API key from "Keys and Endpoint"
3. Get your deployment name from the "Deployments" section

### Azure AI Search
1. Go to Azure Portal → Search services
2. Get your endpoint and API key from "Keys"

## Usage

### Start the Backend Server

```bash
python main.py
```

The API will be available at `http://localhost:8000`

### Access the Frontend

Open your browser and navigate to:
```
http://localhost:8000
```

### API Endpoints

#### Upload Image
```bash
curl -X POST "http://localhost:8000/api/upload" \
  -F "file=@/path/to/image.jpg"
```

Response:
```json
{
  "success": true,
  "image_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "image.jpg",
  "blob_url": "https://storage.blob.core.windows.net/images/550e8400-e29b-41d4-a716-446655440000.jpg",
  "embedding_dimensions": 1536,
  "message": "Image uploaded and indexed successfully"
}
```

#### Search Similar Images
```bash
curl -X POST "http://localhost:8000/api/search" \
  -F "file=@/path/to/search_image.jpg" \
  -F "top_k=10"
```

Response:
```json
{
  "success": true,
  "query_image_embedding_dimensions": 1536,
  "similar_images_count": 10,
  "similar_images": [
    {
      "id": "550e8400-e29b-41d4-a716-446655440000",
      "file_name": "image1.jpg",
      "blob_url": "https://storage.blob.core.windows.net/images/image1.jpg",
      "metadata": {
        "original_filename": "image1.jpg",
        "upload_timestamp": "2024-02-03T10:30:00",
        "file_size": 102400
      },
      "score": 0.95
    }
  ]
}
```

#### Delete Image
```bash
curl -X DELETE "http://localhost:8000/api/images/550e8400-e29b-41d4-a716-446655440000"
```

#### Health Check
```bash
curl http://localhost:8000/api/health
```

## Project Structure

```
imageupload/
├── main.py                 # FastAPI application and endpoints
├── azure_services.py       # Azure services integration (Storage, OpenAI, Search)
├── config.py               # Configuration and environment variables
├── requirements.txt        # Python dependencies
├── .env.example            # Example environment configuration
├── README.md              # This file
└── frontend/
    └── index.html         # Web interface
```

## File Descriptions

### main.py
The main FastAPI application containing:
- `/api/upload` - Upload and index images
- `/api/search` - Search for similar images
- `/api/images/{image_id}` - Delete image
- `/api/health` - Health check endpoint
- Static frontend serving

### azure_services.py
Contains three main service classes:
- `AzureStorageService` - Manages blob storage operations
- `AzureOpenAIService` - Generates vector embeddings from images
- `AzureSearchService` - Performs vector similarity search

### config.py
Loads environment variables from `.env` file and exposes them for use throughout the application.

### frontend/index.html
Responsive web interface with:
- Image upload with drag-and-drop
- Image search functionality
- Real-time results display
- Similarity scoring

## How It Works

### Image Upload Flow
1. User uploads image through web interface
2. Backend receives file and validates it's an image
3. Image is stored in Azure Blob Storage
4. Azure OpenAI Vision analyzes the image and generates embeddings
5. Image metadata and embeddings are indexed in Azure AI Search
6. User receives confirmation with image ID and blob URL

### Image Search Flow
1. User uploads search image through web interface
2. Backend generates embeddings for the search image
3. Azure AI Search performs vector similarity search
4. Returns top 10 most similar images with similarity scores
5. Frontend displays results with images and scores

## Security Considerations

- Store sensitive credentials in `.env` file (not in git)
- Use Azure roles and access keys for authentication
- Implement API authentication in production
- Use HTTPS in production environment
- Validate file types and sizes
- Implement rate limiting for API endpoints

## Troubleshooting

### Connection Errors
- Ensure Azure services are properly configured
- Check `.env` file has correct credentials
- Verify Azure resources exist and are accessible

### Image Not Found After Upload
- Check Azure Storage connection string
- Verify container name is correct
- Check Azure Storage has sufficient quota

### Search Returns No Results
- Ensure images have been uploaded first
- Check Azure AI Search index is properly configured
- Verify embedding dimensions match between services

### Frontend Cannot Connect to Backend
- Ensure backend is running: `python main.py`
- Check if backend is accessible at `http://localhost:8000`
- Verify CORS is enabled (it is by default)

## Performance Tips

- Use smaller image sizes for faster processing
- Batch process multiple images for efficiency
- Monitor Azure Storage and Search quotas
- Cache search results on frontend

## Scaling Considerations

- Implement pagination for large result sets
- Use async processing for bulk uploads
- Consider Azure Functions for serverless deployment
- Implement rate limiting and throttling
- Use CDN for blob storage serving

## License

This project is provided as-is for educational and demonstration purposes.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify Azure resource configuration
3. Check application logs for error messages
4. Review Azure service documentation
