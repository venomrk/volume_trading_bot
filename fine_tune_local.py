import os
# Enable fast downloads
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
# Disable TensorFlow and Keras integration in Transformers
os.environ["USE_TF"] = "0"
os.environ["USE_KERAS"] = "0"
os.environ["WANDB_DISABLED"] = "true"

import torch
# Monkeypatch for unsloth/transformers/torch compatibility issue if needed (keeping it just in case)
for i in range(1, 9):
    if not hasattr(torch, f"int{i}"):
        setattr(torch, f"int{i}", torch.int8)
    if not hasattr(torch, f"uint{i}"):
        setattr(torch, f"uint{i}", torch.uint8)

if __name__ == "__main__":
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling
    )
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    from datasets import Dataset
    import json

    # 1. Configuration
    model_name = "unsloth/Llama-3.2-1B-Instruct"
    
    max_seq_length = 2048
    training_file = r"c:\Users\raksh\Desktop\english\quantum_trade_ai\quantum_trading_universal_1k.jsonl"
    output_dir = "volume_trading_lora"

    print("Loading model with Transformers/PEFT...")
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load Model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True, # Attempt to reduce peak memory usage
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token # Llama usually has no pad token

    # Prepare for kbit training
    model = prepare_model_for_kbit_training(model)

    # 3. Add LoRA Adapters
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. Load, Format & Tokenize Data (Manual Loop)
    print("Loading and formatting data...")
    if not os.path.exists(training_file):
        print(f"Error: {training_file} not found!")
        exit(1)

    input_ids_list = []
    attention_mask_list = []
    
    with open(training_file, "r") as f:
        for line in f:
            item = json.loads(line)
            messages = [
                {"role": "system", "content": item["instruction"]},
                {"role": "user", "content": item["input"]},
                {"role": "assistant", "content": item["output"]}
            ]
            # Apply template manually
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            
            # Tokenize manually
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=max_seq_length,
                padding="max_length", # We pad to max length for simplicity in standard Trainer
                return_tensors="pt"
            )
            input_ids_list.append(tokenized.input_ids[0])
            attention_mask_list.append(tokenized.attention_mask[0])

    print(f"Tokenized {len(input_ids_list)} examples.")

    # Create dataset directly from lists
    # Note: Standard Trainer expects 'labels'. We just copy input_ids to labels.
    # We should mask padding tokens in labels (set to -100)
    labels_list = []
    for input_id, attention_mask in zip(input_ids_list, attention_mask_list):
        # Create labels: copy input_ids
        label = input_id.clone()
        # Set padding tokens to -100
        # If padding is 'max_length', padding tokens are at the end (usually) or defined by tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None:
            label[label == tokenizer.pad_token_id] = -100
        labels_list.append(label)

    dataset = Dataset.from_dict({
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    })
    
    print("Dataset created successfully.")

    # 5. Training Arguments
    trainer = Trainer(
        model = model,
        train_dataset = dataset,
        # Default DataCollator will pad if needed, but we already padded.
        # It handles converting lists of tensors to batch tensors.
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            max_steps = 60,
            learning_rate = 2e-4,
            fp16 = True, # Use fp16 for mixed precision
            logging_steps = 1,
            optim = "adamw_8bit", # bitsandbytes optimizer
            save_strategy = "no", # Save manually at end
            output_dir = "outputs",
            report_to = "none",
            remove_unused_columns = False, # Important when using custom dataset format
        ),
    )

    # 6. Train
    print("Starting fine-tuning...")
    trainer.train()

    # 7. Save
    print(f"Saving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done!")
