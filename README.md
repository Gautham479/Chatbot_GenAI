# Semantic Car Recommendation Chatbot (RAG & FAISS)

https://colab.research.google.com/drive/1jIuUba1e5j2ktFpnxp9UhRmybSZWoPaK?usp=sharing

This repository contains a **Retrieval-Augmented Semantic Recommendation Chatbot** designed to help users search, filter, and find cars based on natural language queries. 

By leveraging advanced natural language processing (NLP), semantic embeddings, and vector similarity search, the chatbot understands user intent (e.g., *"best mileage car under 10 lakh"*) and retrieves the most relevant matches from a comprehensive car dataset.

---

## 🚀 Key Features

- **Semantic Intent Matching**: Resolves queries based on meaning rather than exact keyword matches (e.g., understanding that "cheap" refers to price, "fuel efficient" refers to mileage).
- **Dense Vector Embeddings**: Utilizes the state-of-the-art `BAAI/bge-large-en-v1.5` text-embedding model to build rich vector profiles for cars.
- **Fast Similarity Search**: Employs **FAISS (Facebook AI Similarity Search)** to construct a vector index, enabling sub-millisecond retrieval across the car catalog.
- **Interactive Interface**: Supports console-based CLI loop queries and is structured to easily integrate with UI frameworks like Gradio.

---

## 🛠️ Tech Stack & Dependencies

- **Language**: Python 3.8+
- **Data Manipulation**: `pandas`, `numpy`
- **Vector Embeddings**: `sentence-transformers` (`BAAI/bge-large-en-v1.5`)
- **Vector Search Engine**: `faiss-cpu` (Facebook AI Similarity Search)
- **Deep Learning Framework**: `torch`, `transformers`
- **User Interface (Optional)**: `gradio`

---

## 📐 System Architecture

The chatbot utilizes a Retrieval-Augmented Generation (RAG) style pipeline for vector retrieval:

```mermaid
flowchart TD
    subgraph Data Preparation
        A[cars_ds_final.csv] --> B[Extract Car Specifications]
        B --> C[Generate Text Profiles]
        C --> D[Encode with BGE-Large Embedding Model]
        D --> E[Build FAISS Index FlatL2]
    end

    subgraph Query & Retrieval
        F[User Query] --> G[Encode Query Vector]
        G --> H[Search FAISS Index]
        H --> I[Retrieve Top K Indices]
        I --> J[Fetch Car Specs from Pandas DF]
        J --> K[Format Response Cards]
        K --> L[User Output]
    end
```

---

## 📂 Dataset Information

The system indexes `cars_ds_final.csv`, which contains specifications for over **1,200 Indian market cars** across **141 columns**, including:
* **Make & Model**: Tata, Hyundai, Mahindra, Maruti Suzuki, etc.
* **Price**: Ex-Showroom prices.
* **Fuel Type**: Petrol, Diesel, CNG, Electric.
* **Body Type**: Hatchback, SUV, Sedan, Coupe, etc.
* **Performance Specs**: City Mileage, Transmission type, Seating Capacity, Displacement, Cylinders.

---

## 💻 Code Structure Walkthrough

### 1. Document Profiling
Each car row in the dataset is transformed into a structured text document containing its key characteristics:
```python
texts = []
for _, row in df.iterrows():
    text = f"""
    Car Brand: {row.get('Make', '')}
    Car Model: {row.get('Model', '')}
    Variant: {row.get('Variant', '')}
    Price: {row.get('Ex-Showroom_Price', '')}
    Fuel Type: {row.get('Fuel_Type', '')}
    Body Type: {row.get('Body_Type', '')}
    Mileage: {row.get('City_Mileage', '')}
    Transmission: {row.get('Transmission', '')}
    Seating Capacity: {row.get('Seating_Capacity', '')}
    """
    texts.append(text)
```

### 2. Embedding Generation and FAISS Indexing
The structured profiles are embedded into 1024-dimensional vectors and loaded into a FAISS index:
```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model
model = SentenceTransformer("BAAI/bge-large-en-v1.5")
embeddings = model.encode(texts, show_progress_bar=True)

# Build FAISS similarity index
embedding_array = np.array(embeddings).astype('float32')
index = faiss.IndexFlatL2(embedding_array.shape[1])
index.add(embedding_array)
```

### 3. Semantic Retrieval and Chatbot Formatter
User queries are embedded on-the-fly, searched against the FAISS index, and structured into human-readable Markdown outputs:
```python
def retrieve(query, k=3):
    query_embedding = model.encode([query]).astype('float32')
    distances, indices = index.search(query_embedding, k)
    results = [texts[idx] for idx in indices[0]]
    return results

def chatbot(query):
    try:
        retrieved_docs = retrieve(query, k=3)
        if not retrieved_docs:
            return "Sorry, I could not find matching cars."
        
        answer = "## Recommended Cars\n\n"
        for doc in retrieved_docs:
            lines = doc.split("\n")
            brand, model_name, price, fuel, mileage, body = "Unknown", "Unknown", "N/A", "N/A", "N/A", "N/A"
            for line in lines:
                if "Car Brand:" in line:
                    brand = line.replace("Car Brand:", "").strip()
                elif "Car Model:" in line:
                    model_name = line.replace("Car Model:", "").strip()
                elif "Price:" in line:
                    price = line.replace("Price:", "").strip()
                elif "Fuel Type:" in line:
                    fuel = line.replace("Fuel Type:", "").strip()
                elif "Mileage:" in line:
                    mileage = line.replace("Mileage:", "").strip()
                elif "Body Type:" in line:
                    body = line.replace("Body Type:", "").strip()
            
            answer += f"🚗 **{brand} {model_name}**\n💰 Price: {price}\n⛽ Fuel: {fuel}\n🛣️ Mileage: {mileage}\n🚘 Body Type: {body}\n\n-------------------\n\n"
        return answer
    except Exception as e:
        return f"Error occurred: {str(e)}"
```

---

## 📊 Sample Queries & Outputs

### **Query**: `"best mileage car under 10 lakh"`
```markdown
## Recommended Cars

🚗 **Mahindra Tuv300**
💰 Price: Rs. 9,99,614
⛽ Fuel: Diesel
🛣️ Mileage: 18.49 km/litre
🚘 Body Type: SUV

-------------------

🚗 **Hyundai Grand I10**
💰 Price: Rs. 6,52,328
⛽ Fuel: Petrol
🛣️ Mileage: 18.9 km/litre
🚘 Body Type: Hatchback

-------------------

🚗 **Hyundai Grand I10**
💰 Price: Rs. 7,05,538
⛽ Fuel: Petrol
🛣️ Mileage: 18.9 km/litre
🚘 Body Type: Hatchback

-------------------
```

### **Query**: `"Hyundai Creta models"`
```markdown
## Recommended Cars

🚗 **Hyundai Creta**
💰 Price: Rs. 9,99,990
⛽ Fuel: Diesel
🛣️ Mileage: 21.38 km/litre
🚘 Body Type: SUV

-------------------

🚗 **Hyundai Creta**
💰 Price: Rs. 13,36,033
⛽ Fuel: Diesel
🛣️ Mileage: 17.01 km/litre
🚘 Body Type: SUV

-------------------

🚗 **Hyundai Creta**
💰 Price: Rs. 11,07,167
⛽ Fuel: Diesel
🛣️ Mileage: 21.38 km/litre
🚘 Body Type: SUV

-------------------
```

---

## ⚙️ Installation & Running Guide

Follow these steps to run the chatbot locally:

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Install Required Packages
Install all required libraries using pip:
```bash
pip install sentence-transformers faiss-cpu pandas numpy transformers gradio
```

### 3. Add the Dataset
Ensure `cars_ds_final.csv` is placed in the project root directory.

### 4. Run the Chatbot
Open the Jupyter notebook `Chatbot.ipynb` and run the cells sequentially, or export the cells into a Python file (e.g., `app.py`) and run:
```bash
python app.py
```
