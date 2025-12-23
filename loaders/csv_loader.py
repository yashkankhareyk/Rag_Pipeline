# loaders/csv_loader.py
"""
Intelligent CSV loader - optimized for structured data.
Automatically chunks by rows, with size categories based on row length.
One row = One chunk (perfect for retrieving complete records).
"""

import os
import csv
from typing import List, Dict, Any, Tuple


def analyze_csv_structure(csv_path: str) -> Dict[str, Any]:
    """
    Analyze CSV structure to determine optimal chunking strategy.
    
    Args:
        csv_path: Path to CSV file
    
    Returns:
        Dictionary with CSV metadata
    """
    with open(csv_path, 'r', encoding='utf-8') as f:
        # Auto-detect delimiter
        sample = f.read(2048)
        f.seek(0)
        
        try:
            sniffer = csv.Sniffer()
            delimiter = sniffer.sniff(sample).delimiter
        except:
            delimiter = ','  # Fallback to comma
        
        reader = csv.DictReader(f, delimiter=delimiter)
        
        # Get header row
        headers = reader.fieldnames
        
        # Analyze first few rows to determine average length
        row_lengths = []
        sample_rows = []
        
        for i, row in enumerate(reader):
            if i >= 10:  # Sample first 10 rows
                break
            
            # Calculate row text length
            row_text = " | ".join([f"{k}: {v}" for k, v in row.items() if v])
            row_lengths.append(len(row_text))
            sample_rows.append(row)
        
        avg_row_length = sum(row_lengths) / len(row_lengths) if row_lengths else 0
        
        return {
            'delimiter': delimiter,
            'headers': headers,
            'column_count': len(headers),
            'avg_row_length': avg_row_length,
            'sample_rows': sample_rows
        }


def determine_chunk_size(row_length: int) -> str:
    """
    Determine chunk size category based on row length.
    
    Args:
        row_length: Character length of row
    
    Returns:
        Chunk size category: 'small', 'medium', or 'large'
    """
    if row_length < 300:
        return 'small'
    elif row_length < 800:
        return 'medium'
    else:
        return 'large'


def format_csv_row(row: Dict[str, str], headers: List[str]) -> str:
    """
    Format a CSV row into searchable text.
    
    Args:
        row: Dictionary of column:value pairs
        headers: List of column headers
    
    Returns:
        Formatted text string
    """
    # Create structured text representation
    text_parts = []
    
    for header in headers:
        value = row.get(header, '').strip()
        if value:  # Only include non-empty values
            text_parts.append(f"{header}: {value}")
    
    return "\n".join(text_parts)


def load_csv_records(
    csv_path: str,
    include_headers: bool = True,
    custom_delimiter: str = None
) -> List[Dict[str, Any]]:
    """
    Load CSV file with intelligent chunking.
    Each row becomes one chunk (perfect for retrieving complete records).
    
    Args:
        csv_path: Path to CSV file
        include_headers: Whether to include column names in chunk text
        custom_delimiter: Optional custom delimiter (auto-detected if None)
    
    Returns:
        List of records with text and metadata
    """
    if not os.path.isfile(csv_path):
        print(f"❌ CSV not found: {csv_path}")
        return []
    
    filename = os.path.basename(csv_path)
    print(f"\n📊 Processing CSV: {filename}")
    
    # Analyze CSV structure
    print("🔍 Analyzing CSV structure...")
    try:
        csv_info = analyze_csv_structure(csv_path)
    except Exception as e:
        print(f"❌ Error analyzing CSV: {e}")
        return []
    
    print(f"   Columns: {csv_info['column_count']}")
    print(f"   Headers: {', '.join(csv_info['headers'][:5])}{'...' if len(csv_info['headers']) > 5 else ''}")
    print(f"   Average row length: {csv_info['avg_row_length']:.0f} characters")
    
    # Determine typical chunk size
    typical_chunk_size = determine_chunk_size(csv_info['avg_row_length'])
    print(f"   Detected chunk size: {typical_chunk_size}")
    
    records = []
    
    # Use detected or custom delimiter
    delimiter = custom_delimiter if custom_delimiter else csv_info['delimiter']
    
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            
            for row_idx, row in enumerate(reader):
                # Format row as searchable text
                if include_headers:
                    row_text = format_csv_row(row, csv_info['headers'])
                else:
                    # Just values, separated by spaces
                    row_text = " ".join([v.strip() for v in row.values() if v])
                
                if not row_text.strip():
                    continue
                
                # Determine chunk size for this specific row
                chunk_size = determine_chunk_size(len(row_text))
                
                # Create metadata
                metadata = {
                    "source": filename,
                    "source_type": "csv",
                    "chunk_size": chunk_size,
                    "row": row_idx + 1,
                    "chunk_index": 0,  # Each row is one chunk
                    "char_count": len(row_text),
                    "column_count": len([v for v in row.values() if v])
                }
                
                # Store original row data for reference
                metadata["original_row"] = row
                
                records.append({
                    "text": row_text,
                    "metadata": metadata
                })
        
        # Summary by chunk size
        size_counts = {}
        for record in records:
            size = record['metadata']['chunk_size']
            size_counts[size] = size_counts.get(size, 0) + 1
        
        print(f"\n✅ Created {len(records)} records:")
        for size, count in sorted(size_counts.items()):
            print(f"   📌 {size.capitalize()}: {count} rows")
        
        return records
        
    except Exception as e:
        print(f"❌ Error reading CSV: {e}")
        import traceback
        traceback.print_exc()
        return []


def load_multiple_csvs(
    csv_paths: List[str],
    include_headers: bool = True
) -> List[Dict[str, Any]]:
    """
    Load multiple CSV files.
    
    Args:
        csv_paths: List of CSV file paths
        include_headers: Whether to include column names in chunk text
    
    Returns:
        Combined list of records from all CSVs
    """
    all_records = []
    
    for csv_path in csv_paths:
        records = load_csv_records(csv_path, include_headers)
        all_records.extend(records)
    
    if all_records:
        print(f"\n✅ Total records from {len(csv_paths)} CSV files: {len(all_records)}")
    
    return all_records


# ========== Example Usage & Testing ==========
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python csv_loader.py <path_to_csv>")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    
    print("=" * 80)
    print("CSV LOADER TEST")
    print("=" * 80)
    
    # Load CSV
    records = load_csv_records(csv_path)
    
    # Show sample records
    if records:
        print("\n" + "=" * 80)
        print("SAMPLE RECORDS")
        print("=" * 80)
        
        for i, record in enumerate(records[:3], 1):
            print(f"\nRecord {i}:")
            print(f"Chunk Size: {record['metadata']['chunk_size']}")
            print(f"Row: {record['metadata']['row']}")
            print(f"Text Preview:\n{record['text'][:200]}...")
            print("-" * 80)