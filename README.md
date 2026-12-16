# Assignment 1B, Variant 2: Azure Troubleshooting Assistant

Submission files for Assignment 1B (Domain LLM Adaptation & Production Optimization): `Qwen/Qwen3-1.7B` fine-tuned with QLoRA (Adapter C) as a Tier-1 Azure support assistant for Virtual Machines, Networking and AKS.

| Member | Name | Roll number |
|---|---|---|
| Member 1 | Puram Vineet | 2025AA05933 |
| Member 2 | Dalvi Namita Vishnu Veena | 2025AB05263 |
| Member 3 | Adithya P L V S | 2025AB05088 |
| Member 4 | Singh Akash Arvind Maya | 2025AA05207 |

| # | Deliverable | File |
|---|---|---|
| 1 | Notebook with all outputs (Parts A to C) | [`Assignment_1B_Variant2.ipynb`](Assignment_1B_Variant2.ipynb) |
| 2 | HTML export of the notebook | [`Assignment_1B_Variant2.html`](Assignment_1B_Variant2.html) |
| 3 | Instruction dataset used for fine-tuning (`instruction`, `response`) | [`instruction_dataset.jsonl`](instruction_dataset.jsonl) (400 pairs) |
| 4 | Cleaned domain corpus | [`domain_corpus/`](domain_corpus/) (218 `.txt` files) |
| 5 | Custom-variant template | [`Custom_Variant_Template_Azure.pdf`](Custom_Variant_Template_Azure.pdf) |

## Running everything in one session

[`final_run_member3_v2.ipynb`](final_run_member3_v2.ipynb) runs Parts A to C and the extension top to bottom on one CUDA GPU. It reads the 254 source PDFs in `raw_pdfs/` and the logged B1 generation, judge and review files in `outputs/` (`b1v7_*`), and it writes every result to `outputs/final_run/` and the dataset to `instruction_dataset.jsonl`. `Assignment_1B_Variant2.ipynb` is this notebook as executed on an NVIDIA A100 80 GB (Python 3.11, torch 2.10.0+cu126) on 16 Dec 2026, with the written inferences added.

```
pip uninstall -y torchvision torchaudio
pip install --extra-index-url https://download.pytorch.org/whl/cu126 "torch==2.10.0+cu126" transformers==5.23.0 peft==0.22.0 trl==1.18.2 bitsandbytes==0.50.2 accelerate datasets "jinja2>=3.1" "numpy>=2.1,<2.4" scipy pandas matplotlib langdetect datasketch rouge-score pymupdf ipykernel
pip uninstall -y triton
```

The `cu126` build of torch runs on NVIDIA drivers from 525 upward (CUDA 12.x); newer default builds need a newer driver. torchvision and torchaudio are removed because transformers imports them whenever they are installed, and a copy built for a different torch fails on import. Triton is removed because TRL uses it for the training loss when present and it needs a C compiler; without it TRL uses its plain PyTorch path. Set `HF_HOME` to a disk with about 6 GB free before the first model download.

Then open the notebook and run all cells. GPUs with native bf16 (compute capability 8.0 or higher, e.g. A100, L4, RTX 30/40) train in bf16; older GPUs such as the T4 train in fp16.

[`b1_generate_v7.py`](b1_generate_v7.py) produced the B1 log before the notebook ran. It is only needed to regenerate the dataset, and it requires a GPU that fits `Qwen/Qwen3-30B-A3B-Instruct-2507` in bf16 (about 60 GB of weights).
