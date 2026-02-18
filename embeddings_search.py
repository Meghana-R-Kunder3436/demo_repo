"""
Azure Blob Storage and AI Search Integration
Handles image storage and vector search operations
"""
import base64
import io
import json
import os
from typing import List, Dict, Any
from azure.storage.blob import BlobServiceClient
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI
import config

# Disable httpx proxies to avoid compatibility issues
os.environ['HTTPX_DISABLE_PROXIES'] = 'true'


class BlobStorageManager:
    """Manages image uploads and downloads from Azure Blob Storage"""
    
    def __init__(self):
        self.blob_service_client = BlobServiceClient.from_connection_string(
            config.AZURE_STORAGE_CONNECTION_STRING
        )
        self.container_client = self.blob_service_client.get_container_client(
            config.AZURE_CONTAINER_NAME
        )
        # Ensure container exists
        try:
            self.container_client.get_container_properties()
        except Exception:
            self.container_client.create_container()
    
    def upload_image(self, file_data: bytes, file_name: str) -> str:
        """
        Upload image to Azure Blob Storage
        Returns the blob URL
        """
        try:
            blob_client = self.blob_service_client.get_blob_client(
                container=config.AZURE_CONTAINER_NAME,
                blob=file_name
            )
            blob_client.upload_blob(file_data, overwrite=True)
            return blob_client.url
        except Exception as e:
            raise Exception(f"Error uploading image to blob storage: {str(e)}")
    
    def get_image_by_id_prefix(self, image_id: str) -> str:
        """
        Find the blob file name by searching for files with the image_id prefix
        Since files are named as {image_id}_{filename}, we can find them by prefix
        """
        try:
            # List all blobs in the container
            blobs = self.container_client.list_blobs()
            for blob in blobs:
                if blob.name.startswith(image_id):
                    return blob.name
            return ""
        except Exception as e:
            print(f"Warning: Could not find blob for image_id {image_id}: {str(e)}")
            return ""
    
    def get_image_url(self, file_name: str) -> str:
        """Get the URL of an image in blob storage"""
        try:
            blob_client = self.blob_service_client.get_blob_client(
                container=config.AZURE_CONTAINER_NAME,
                blob=file_name
            )
            return blob_client.url
        except Exception as e:
            print(f"Warning: Could not get URL for {file_name}: {str(e)}")
            return ""
    
    def download_image(self, file_name: str) -> bytes:
        """Download image from Azure Blob Storage"""
        try:
            blob_client = self.blob_service_client.get_blob_client(
                container=config.AZURE_CONTAINER_NAME,
                blob=file_name
            )
            download_stream = blob_client.download_blob()
            return download_stream.readall()
        except Exception as e:
            raise Exception(f"Error downloading image: {str(e)}")


class EmbeddingsManager:
    """Manages image embedding generation using Azure OpenAI"""
    
    def __init__(self):
        try:
            self.client = AzureOpenAI(
                api_key=config.AZURE_OPENAI_API_KEY,
                api_version=config.AZURE_OPENAI_API_VERSION,
                azure_endpoint=config.AZURE_OPENAI_ENDPOINT
            )
        except TypeError as e:
            if 'proxies' in str(e):
                # Fallback for httpx compatibility issues
                import httpx
                self.client = AzureOpenAI(
                    api_key=config.AZURE_OPENAI_API_KEY,
                    api_version=config.AZURE_OPENAI_API_VERSION,
                    azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
                    http_client=httpx.Client(verify=True, trust_env=False)
                )
            else:
                raise
    
    def analyze_image(self, blob_url: str) -> str:
        """
        Use Azure OpenAI Vision to analyze an image and generate a detailed description
        This description will be used for embeddings to understand image content
        """
        try:
            response = self.client.chat.completions.create(
                model=config.AZURE_OPENAI_CHAT_DEPLOYMENT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Describe this image in detail. What objects, colors, activities, and characteristics do you see? Be specific and descriptive."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": blob_url
                                }
                            }
                        ]
                    }
                ],
                max_tokens=500
            )
            
            description = response.choices[0].message.content
            print(f"📝 Image analysis: {description[:100]}...")
            return description
        except Exception as e:
            # Fallback to a generic description if Vision fails
            print(f"Warning: Could not analyze image with Vision: {str(e)}")
            return "Image uploaded to system"
    
    def generate_embedding(self, text_or_url: str) -> List[float]:
        """
        Generate embedding using Azure OpenAI text-embedding-ada-002
        Works with text descriptions of images
        Returns embedding vector
        """
        try:
            response = self.client.embeddings.create(
                input=text_or_url,
                model=config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
            )
            return response.data[0].embedding
        except Exception as e:
            raise Exception(f"Error generating embedding: {str(e)}")


class AISearchManager:
    """Manages Azure AI Search index operations"""
    
    def __init__(self, blob_manager=None):
        self.search_client = SearchClient(
            endpoint=config.AZURE_SEARCH_ENDPOINT,
            index_name=config.AZURE_SEARCH_INDEX_NAME,
            credential=AzureKeyCredential(config.AZURE_SEARCH_KEY)
        )
        self.blob_manager = blob_manager  # Reference to blob manager for URL retrieval
    
    def index_image(self, image_id: str, file_name: str, blob_url: str, 
                   embedding: List[float], metadata: Dict[str, Any] = None) -> bool:
        """
        Index an image with its embedding in Azure AI Search
        Only stores id and embedding (the index only supports these fields)
        File names can be retrieved from blob storage by image_id prefix
        """
        try:
            # Create document with only the core fields
            document = {
                "id": image_id,
                "embedding": embedding
            }
            
            result = self.search_client.upload_documents(documents=[document])
            return result[0].succeeded
        except Exception as e:
            raise Exception(f"Error indexing image: {str(e)}")
    
    def search_similar_images(self, embedding: List[float], k: int = 10) -> List[Dict]:
        """
        Search for TRULY similar images only
        
        How it works:
        1. Takes the embedding (vector) of uploaded image
        2. Compares it against all images in index
        3. Returns similarity score (0.0 to 1.0)
        4. Only shows images with score >= 0.88 (88% match threshold)
        
        Score meanings:
        - 1.0 = Exact same image (100% match)
        - 0.95+ = Extremely similar (same subject/type)
        - 0.88-0.95 = Very similar (show these)
        - 0.75-0.88 = Somewhat similar (don't show - too different)
        - <0.75 = Different (clearly different images)
        """
        try:
            # Create a VectorizedQuery for vector search
            vector_query = VectorizedQuery(
                vector=embedding,
                k_nearest_neighbors=1000,  # Get all images with scores
                fields="embedding"
            )
            
            # Perform vector similarity search - returns all images with scores
            results = self.search_client.search(
                search_text="*",
                vector_queries=[vector_query],
                select=["id"],
                top=1000  # Get all available images
            )
            
            similar_images = []
            for result in results:
                score = result.get("@search.score", 0)
                
                # VERY STRICT THRESHOLD: Only include images with 92%+ similarity
                # Changed from 0.88 to 0.92 to filter out similar but different items
                # Examples:
                # - Carrot vs Carrot: 0.95+ ✅ SHOW
                # - Carrot vs Apple: 0.87-0.91 ❌ DON'T SHOW (too different)
                # - Elephant vs Elephant: 0.96+ ✅ SHOW
                # - Elephant vs Tiger: 0.80-0.88 ❌ DON'T SHOW (different animals)
                if score >= 0.92:
                    image_id = result.get("id")
                    # Find the file name from blob storage using image_id prefix
                    file_name = self.blob_manager.get_image_by_id_prefix(image_id)
                    # Get blob URL from file name
                    blob_url = self.blob_manager.get_image_url(file_name) if file_name else ""
                    
                    similar_images.append({
                        "id": image_id,
                        "file_name": file_name,
                        "blob_url": blob_url,
                        "score": score,
                        "similarity_percentage": round(score * 100, 1)  # Convert to percentage
                    })
            
            # Sort by similarity score (highest first)
            similar_images.sort(key=lambda x: x['score'], reverse=True)
            
            return similar_images
        except Exception as e:
            raise Exception(f"Error searching similar images: {str(e)}")
    
    def get_available_image_ids(self) -> List[str]:
        """Get list of all image IDs in the index"""
        try:
            results = self.search_client.search(
                search_text="*",
                select=["id"],
                top=1000
            )
            
            image_ids = []
            for result in results:
                image_ids.append(result.get("id"))
            
            return image_ids
        except Exception as e:
            print(f"Warning: Could not retrieve image IDs: {str(e)}")
            return []
    
    def get_available_images(self) -> List[Dict]:
        """Get list of all images with their metadata"""
        try:
            results = self.search_client.search(
                search_text="*",
                select=["id"],
                top=1000
            )
            
            images = []
            for result in results:
                image_id = result.get("id")
                # Find the file name from blob storage
                file_name = self.blob_manager.get_image_by_id_prefix(image_id)
                blob_url = self.blob_manager.get_image_url(file_name) if file_name else ""
                
                images.append({
                    "id": image_id,
                    "file_name": file_name,
                    "blob_url": blob_url
                })
            
            return images
        except Exception as e:
            print(f"Warning: Could not retrieve images: {str(e)}")
            return []


# Initialize managers
blob_manager = BlobStorageManager()
embeddings_manager = EmbeddingsManager()
search_manager = AISearchManager(blob_manager=blob_manager)  # Pass blob_manager for URL retrieval
