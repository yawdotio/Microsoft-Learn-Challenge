"""Data preprocessing utilities."""

import argparse
from pathlib import Path
import pandas as pd
from typing import Optional


class DataPreprocessor:
    """Preprocessor for text data."""
    
    def __init__(self, tokenizer_name: str = "gpt2"):
        """Initialize preprocessor.
        
        Args:
            tokenizer_name: Name of the tokenizer to use
        """
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    def process_file(self, input_path: Path, output_path: Path):
        """Process a single file.
        
        Args:
            input_path: Path to input file
            output_path: Path to save processed data
        """
        # Load data
        if input_path.suffix == '.csv':
            df = pd.read_csv(input_path)
        elif input_path.suffix == '.json':
            df = pd.read_json(input_path)
        else:
            raise ValueError(f"Unsupported file format: {input_path.suffix}")
        
        # Process data (example)
        # Add your processing logic here
        
        # Save processed data
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Processed data saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess data")
    parser.add_argument("--input", type=str, required=True, help="Input data path")
    parser.add_argument("--output", type=str, required=True, help="Output data path")
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="Tokenizer name")
    
    args = parser.parse_args()
    
    preprocessor = DataPreprocessor(tokenizer_name=args.tokenizer)
    preprocessor.process_file(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
