"""
Test script for image upload API endpoint
Usage: python test_image_upload.py <image_path>
"""

import requests
import sys
import json

def test_image_upload(image_path):
    """Test the /upload_image endpoint"""
    
    url = "http://localhost:5000/upload_image"
    
    try:
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(url, files=files)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Success!")
            print(f"\n📊 Results:")
            print(f"   Faces detected: {result['faces_count']}")
            print(f"   Model used: {result['model']}")
            
            for idx, face in enumerate(result['faces'], 1):
                print(f"\n   Face {idx}:")
                print(f"      Emotion: {face['emotion']}")
                print(f"      Confidence: {face['confidence']}%")
                print(f"      Bounding box: {face['bbox']}")
                print(f"      Top 3 emotions:")
                
                # Sort probabilities
                probs = sorted(face['probabilities'].items(), 
                             key=lambda x: x[1], reverse=True)[:3]
                for emo, prob in probs:
                    print(f"         {emo}: {prob}%")
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.json())
    
    except FileNotFoundError:
        print(f"❌ File not found: {image_path}")
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to server. Is the app running?")
        print("   Start it with: python app.py")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_image_upload.py <image_path>")
        print("Example: python test_image_upload.py my_photo.jpg")
    else:
        test_image_upload(sys.argv[1])