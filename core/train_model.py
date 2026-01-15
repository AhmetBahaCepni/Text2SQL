import os
import sys
import warnings

# Set cache to D: drive BEFORE importing transformers/datasets
# This fixes the C: drive space issue and high RAM usage (by allowing proper caching)
os.environ["HF_HOME"] = "D:/huggingface" 
os.environ["TRANSFORMERS_CACHE"] = "D:/huggingface"

import torch
from transformers import (
    T5ForConditionalGeneration, 
    AutoTokenizer, 
    Trainer, 
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from transformers.trainer_utils import get_last_checkpoint
import traceback

from datasets import Dataset

# Add parent dir to path to import sibling modules if needed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from neural_nlp2sql.dataset_loader import DatasetLoader

warnings.filterwarnings("ignore")

def train_codet5(
    data_path: str, 
    output_dir: str = "trained_model", 
    model_name: str = "Salesforce/codet5-small",  # Small model for faster training
    epochs: int = 3,
    batch_size: int = 16  # Larger batch with smaller model
):
    print(f"🚀 Starting training pipeline for {model_name}")
    print(f"📂 Loading data from {data_path}")
    
    # GPU Check - Fail fast if no GPU
    if not torch.cuda.is_available():
        print("❌ CUDA not available! Training would be extremely slow on CPU.")
        print("   Please install PyTorch with CUDA support.")
        return
    device = torch.device("cuda")
    print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Check for checkpoint early to determine model_name
    last_checkpoint = None
    if os.path.exists(output_dir):
        last_checkpoint = get_last_checkpoint(output_dir)
        if last_checkpoint:
            print(f"⏩ Found checkpoint: {last_checkpoint}. Using it as model source.")
            model_name = last_checkpoint

    # 1. Load and Prepare Data

    loader = DatasetLoader()
    try:
        if not os.path.exists(data_path) and "/" in data_path and not ".json" in data_path:
             # Check if it's the text2Sql_v3 dataset
             if "text2Sql_v3" in data_path or "ikuldeep1" in data_path:
                 loader.load_text2sql_v3(complexity_filter="basic SQL")
             else:
                 # Assume it's a HF Hub identifier like 'trl-lab/SQaLe...'
                 loader.load_from_hub(data_path)
        else:
            # Auto-detect format or try both
            # First try custom JSON
            try:
                loader.load_custom_json(data_path)
            except Exception:
                # If custom failed, maybe it's spider? (Not implemented fully but placeholder)
                pass

            # If still empty, check for bootstrap condition
            if not loader.data and "training_data.json" in data_path:
                print("⚠️ Standard load failed or empty. Attempting to bootstrap from legacy format...")
                
                # Use importlib to avoid collision with installed 'nlp2sql' package
                import importlib.util
                nlp2sql_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nlp2sql.py")
                spec = importlib.util.spec_from_file_location("nlp2sql_local", nlp2sql_path)
                nlp2sql_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(nlp2sql_module)
                
                old_engine = nlp2sql_module.SelfLearningDatabaseNLP()
                loader.bootstrap_from_legacy(data_path, old_engine)

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return


    # Convert to T5 format
    raw_data = loader.format_for_t5()
    
    if not raw_data:
        print("❌ No data loaded! Exiting.")
        return
        
    print(f"📊 Training on {len(raw_data)} examples")
    print(f"   Example Input:  {raw_data[0]['source']}")
    print(f"   Example Output: {raw_data[0]['target']}")

    
    # Create HuggingFace Dataset
    if isinstance(raw_data, Dataset):
        hf_dataset = raw_data
        print("✅ Using HuggingFace Dataset directly (Memory Optimized)")
    else:
        hf_dataset = Dataset.from_list(raw_data)

    
    # Split Train/Val
    dataset_split = hf_dataset.train_test_split(test_size=0.1)
    train_dataset = dataset_split["train"]
    eval_dataset = dataset_split["test"]

    # 2. Initialize Model and Tokenizer
    print("🔄 Loading Tokenizer and Model...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        print(f"⚠️ AutoTokenizer failed ({e}), trying legacy T5Tokenizer...")
        from transformers import T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
        
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)  # Explicitly move model to GPU
    print(f"📍 Model loaded on: {next(model.parameters()).device}")
    
    # 3. Preprocessing Function
    def preprocess_function(examples):
        inputs = examples["source"]
        targets = examples["target"]
        
        # Tokenize inputs
        model_inputs = tokenizer(
            inputs, 
            max_length=512, 
            padding="max_length", 
            truncation=True
        )
        
        # Tokenize targets
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                targets, 
                max_length=128, 
                padding="max_length", 
                truncation=True
            )
            
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("⚙️  Tokenizing dataset...")
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_eval = eval_dataset.map(preprocess_function, batched=True)

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=2,
        fp16=True,  # GPU is guaranteed available at this point
        report_to="none",
        # GPU Performance Optimizations
        dataloader_num_workers=0,  # Windows has issues with multiprocessing
        dataloader_pin_memory=True,
        gradient_accumulation_steps=2,  # Effective batch = batch_size * 2
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    # 5. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # 6. Train
    # 6. Train
    print("🏋️‍♂️  Training started...")
    
    # last_checkpoint is already determined above

    if last_checkpoint:
        print(f"⏩ Resuming from checkpoint: {last_checkpoint}")

    try:

        trainer.train(resume_from_checkpoint=last_checkpoint)
    except Exception as e:
        print(f"❌ Training crashed: {e}")
        with open("crash_log.txt", "w") as f:
            f.write(traceback.format_exc())
        print("📝 Crash log saved to crash_log.txt")
        return

    
    # 7. Save
    print(f"💾 Saving final model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✅ Training complete!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to training data (json or HF dataset)")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--out", type=str, default="trained_model", help="Output directory")
    parser.add_argument("--model_name", type=str, default="Salesforce/codet5-small", help="Model name (codet5-small for fast, codet5-base for quality)")
    
    args = parser.parse_args()
    
    train_codet5(
        data_path=args.data,
        output_dir=args.out,
        epochs=args.epochs,
        model_name=args.model_name
    )
