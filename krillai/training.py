"""LoRA, SFT and GRPO configuration/builders tuned for a single NVIDIA L4."""

from __future__ import annotations

ATTENTION_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_PROJECTIONS = ["gate_proj", "up_proj", "down_proj"]


def make_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    target_modules: list[str] | None = None,
    task_type: str = "CAUSAL_LM",
):
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules or ATTENTION_PROJECTIONS,
        task_type=task_type,
    )


def make_sft_config(
    output_dir: str,
    max_length: int = 512,
    per_device_train_batch_size: int = 16,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 2e-4,
    logging_steps: int = 50,
    num_train_epochs: int = 1,
    bf16: bool = True,
    optim: str = "paged_adamw_32bit",
    report_to: str = "none",
    assistant_only_loss: bool = True,
):
    from trl import SFTConfig

    return SFTConfig(
        output_dir=str(output_dir),
        max_length=max_length,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        num_train_epochs=num_train_epochs,
        bf16=bf16,
        optim=optim,
        report_to=report_to,
        assistant_only_loss=assistant_only_loss,
    )


def make_grpo_config(
    output_dir: str,
    max_completion_length: int = 32,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 8,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 5e-6,
    logging_steps: int = 10,
    num_train_epochs: int = 1,
    bf16: bool = True,
    tf32: bool = True,
    optim: str = "adamw_torch_fused",
    activation_checkpointing: bool = False,
    report_to: str = "none",
    weight_decay: float = 0.0,
    temperature: float = 0.7,
    num_generations: int = 8,
    use_vllm: bool = True,
    vllm_gpu_memory_utilization: float = 0.4,
):
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=str(output_dir),
        max_completion_length=max_completion_length,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        num_train_epochs=num_train_epochs,
        bf16=bf16,
        tf32=tf32,
        optim=optim,
        activation_checkpointing=activation_checkpointing,
        report_to=report_to,
        weight_decay=weight_decay,
        temperature=temperature,
        num_generations=num_generations,
        use_vllm=use_vllm,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
    )


def build_sft_trainer(model, tokenizer, train_dataset, eval_dataset=None, peft_config=None, args=None):
    from trl import SFTTrainer

    return SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=args,
    )


def build_grpo_trainer(model, tokenizer, train_dataset, reward_funcs, args=None):
    from trl import GRPOTrainer

    return GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_dataset,
    )
