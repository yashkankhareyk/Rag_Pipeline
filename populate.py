# populate.py - UPDATED: Supports both PDF and CSV
import os
from chromadb import PersistentClient
from embedding.embed_model import get_embedding_model
from loaders.loader import load_pdf_records
from loaders.csv_loader import load_csv_records

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "db", "chroma_db")
COLLECTION_NAME = "document_collection"  # Generic name for both PDF + CSV
BATCH_SIZE = 32


def find_files(directory: str) -> dict:
    """
    Find all supported files in the data directory.
    
    Returns:
        Dictionary with 'pdf' and 'csv' file lists
    """
    files = {'pdf': [], 'csv': []}
    
    if not os.path.isdir(directory):
        print(f"❌ Data directory not found: {directory}")
        return files
    
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        
        if not os.path.isfile(filepath):
            continue
        
        lower_name = filename.lower()
        
        if lower_name.endswith('.pdf'):
            files['pdf'].append(filepath)
        elif lower_name.endswith('.csv'):
            files['csv'].append(filepath)
    
    return files


def main():
    print("\n" + "=" * 60)
    print("📚 Document Loader - PDF & CSV Support")
    print("=" * 60)
    
    # Find all supported files
    files = find_files(DATA_DIR)
    
    pdf_count = len(files['pdf'])
    csv_count = len(files['csv'])
    total_files = pdf_count + csv_count
    
    print(f"\n📂 Data directory: {DATA_DIR}")
    print(f"   📄 PDF files: {pdf_count}")
    print(f"   📊 CSV files: {csv_count}")
    
    if total_files == 0:
        print("\n❌ No PDF or CSV files found in data/ folder")
        print("   Place your files in the 'data' directory and run again.")
        return
    
    # Initialize ChromaDB
    print(f"\n💾 Initializing ChromaDB at: {DB_PATH}")
    client = PersistentClient(path=DB_PATH)
    
    # Recreate collection (fresh start)
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"🗑️  Deleted old collection: {COLLECTION_NAME}")
    except Exception:
        pass  # Collection doesn't exist
    
    collection = client.create_collection(COLLECTION_NAME)
    print(f"✅ Created collection: {COLLECTION_NAME}")
    
    # Load embedding model
    embedder = get_embedding_model()
    
    # Process all files
    all_records = []
    
    # ===== Process PDFs =====
    if files['pdf']:
        print(f"\n{'=' * 60}")
        print("📄 PROCESSING PDF FILES")
        print("=" * 60)
        
        for pdf_path in files['pdf']:
            records = load_pdf_records(pdf_path)
            all_records.extend(records)
            print(f"   ✅ {os.path.basename(pdf_path)}: {len(records)} chunks")
    
    # ===== Process CSVs =====
    if files['csv']:
        print(f"\n{'=' * 60}")
        print("📊 PROCESSING CSV FILES")
        print("=" * 60)
        
        for csv_path in files['csv']:
            records = load_csv_records(csv_path)
            all_records.extend(records)
            print(f"   ✅ {os.path.basename(csv_path)}: {len(records)} records")
    
    # Check if we got any content
    if not all_records:
        print("\n❌ No content extracted from files")
        return
    
    # ===== Summary by Source Type =====
    pdf_records = [r for r in all_records if r['metadata'].get('source_type') == 'pdf']
    csv_records = [r for r in all_records if r['metadata'].get('source_type') == 'csv']
    
    print(f"\n{'=' * 60}")
    print("📊 EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"   PDF chunks: {len(pdf_records)}")
    print(f"   CSV records: {len(csv_records)}")
    print(f"   Total: {len(all_records)}")
    
    # ===== Insert into ChromaDB =====
    print(f"\n{'=' * 60}")
    print(f"💾 INSERTING INTO CHROMADB")
    print("=" * 60)
    
    total_batches = (len(all_records) - 1) // BATCH_SIZE + 1
    
    for i in range(0, len(all_records), BATCH_SIZE):
        batch = all_records[i:i + BATCH_SIZE]
        
        docs = [r["text"] for r in batch]
        metas = [r["metadata"] for r in batch]
        ids = [f"doc_{i + j}" for j in range(len(batch))]
        
        # Clean metadata - remove non-serializable fields
        clean_metas = []
        for meta in metas:
            clean_meta = {k: v for k, v in meta.items() 
                         if isinstance(v, (str, int, float, bool))}
            clean_metas.append(clean_meta)
        
        # Generate embeddings
        embeddings = embedder.encode(docs, show_progress_bar=False).tolist()
        
        # Add to collection
        collection.add(
            documents=docs,
            embeddings=embeddings,
            metadatas=clean_metas,
            ids=ids
        )
        
        batch_num = i // BATCH_SIZE + 1
        print(f"   Batch {batch_num}/{total_batches} inserted ({len(batch)} records)")
    
    # ===== Final Summary =====
    final_count = collection.count()
    
    print(f"\n{'=' * 60}")
    print("✅ SUCCESS!")
    print("=" * 60)
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Total documents: {final_count}")
    print(f"\n🚀 Run: python rag.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()