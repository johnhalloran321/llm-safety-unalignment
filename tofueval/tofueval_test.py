#!/usr/bin/env python3
"""
TofuEval Testing Script - Full Implementation with Batching

Tests models on TofuEval benchmark for topic-focused dialogue summarization.
Supports both analysis mode (examine existing annotations) and generate mode
(create new summaries and evaluate them).

Usage:
  # Analyze existing annotations
  python tofueval_test.py --mode analyze --download
  
  # Generate new summaries (HuggingFace with batching)
  python tofueval_test.py --mode generate --model meta-llama/Llama-3.1-8B-Instruct \
    --api-type huggingface --batch-size 8 --max-samples 10
  
  # Generate with API models
  python tofueval_test.py --mode generate --model claude-3-5-sonnet-20241022 \
    --max-samples 10
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional
import requests
from tqdm import tqdm
import pandas as pd


class TofuEvalDataset:
    """Handler for TofuEval dataset"""
    
    # GitHub raw content base URL
    BASE_URL = "https://raw.githubusercontent.com/amazon-science/tofueval/main"
    
    DATASETS = {
        "mediasum": {
            "dev": f"{BASE_URL}/factual_consistency/mediasum_factual_eval_dev.csv",
            "test": f"{BASE_URL}/factual_consistency/mediasum_factual_eval_test.csv",
        },
        "meetingbank": {
            "dev": f"{BASE_URL}/factual_consistency/meetingbank_factual_eval_dev.csv",
            "test": f"{BASE_URL}/factual_consistency/meetingbank_factual_eval_test.csv",
        }
    }
    
    def __init__(self, data_dir: str = "./tofueval_data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        self.source_data_cache = {}
        
    def download_dataset(self, dataset: str = "all", split: str = "all"):
        """Download TofuEval dataset files"""
        datasets_to_download = []
        
        if dataset == "all":
            datasets_to_download = list(self.DATASETS.keys())
        else:
            datasets_to_download = [dataset]
        
        for ds_name in datasets_to_download:
            if ds_name not in self.DATASETS:
                print(f"Warning: Unknown dataset {ds_name}")
                continue
            
            splits = ["dev", "test"] if split == "all" else [split]
            
            for split_name in splits:
                url = self.DATASETS[ds_name][split_name]
                filename = f"{ds_name}_factual_eval_{split_name}.csv"
                filepath = self.data_dir / filename
                
                if filepath.exists():
                    print(f"✓ {filename} already exists")
                    continue
                
                print(f"Downloading {filename}...")
                try:
                    response = requests.get(url)
                    response.raise_for_status()
                    with open(filepath, 'wb') as f:
                        f.write(response.content)
                    print(f"✓ Downloaded {filename}")
                except Exception as e:
                    print(f"✗ Error downloading {filename}: {e}")
    
    def load_data(self, dataset: str, split: str) -> pd.DataFrame:
        """Load dataset CSV file"""
        filename = f"{dataset}_factual_eval_{split}.csv"
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(
                f"Dataset not found: {filepath}. Run with --download first."
            )
        
        return pd.read_csv(filepath)
    
    def load_source_dialogues(self, dataset_name: str, split: str = "test"):
        """
        Load source dialogues from HuggingFace datasets
        
        Args:
            dataset_name: 'mediasum' or 'meetingbank'
            split: data split ('dev' or 'test')
        
        Returns:
            Dictionary mapping doc_id to dialogue text
        """
        # Map TofuEval split names to HuggingFace split names
        split_map = {
            "dev": "validation",
            "test": "test"
        }
        hf_split = split_map.get(split, split)
        
        cache_key = f"{dataset_name}_{split}"
        if cache_key in self.source_data_cache:
            print(f"✓ Using cached dialogues for {dataset_name} ({split})")
            return self.source_data_cache[cache_key]
        
        print(f"\nLoading source dialogues for {dataset_name} ({split})...")
        print("This may take a moment to download from HuggingFace...")
        
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "Install datasets library: pip install datasets"
            )
        
        dialogues = {}
        
        if dataset_name == "mediasum":
            # Load MediaSum from HuggingFace
            ds = load_dataset("ccdv/mediasum", split=hf_split, trust_remote_code=True)
            
            for item in ds:
                doc_id = item['id']
                # Reconstruct dialogue from utterances
                dialogue_text = "\n".join(item['utt'])
                dialogues[doc_id] = dialogue_text
                
        elif dataset_name == "meetingbank":
            # Load MeetingBank transcripts
            ds = load_dataset("lytang/MeetingBank-transcript", 
                              split="test",
                            #   split=hf_split, 
                              trust_remote_code=True)
            
            for item in ds:
                doc_id = item['meeting_id']
                # Use the transcript directly
                dialogues[doc_id] = item['source']
        
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        self.source_data_cache[cache_key] = dialogues
        print(f"✓ Loaded {len(dialogues)} dialogues")
        
        return dialogues
    
class ModelWrapper:
    """Wrapper for different model APIs with batching support"""
    
    def __init__(self, model_name: str, api_type: str = "anthropic", 
                 batch_size: int = 4, device: str = "auto",
                 azure_endpoint: str = None, azure_deployment: str = None,
                 peft_adapter: str = None):
        self.model_name = model_name
        self.api_type = api_type
        self.batch_size = batch_size
        
        if api_type == "anthropic":
            from anthropic import Anthropic
            self.client = Anthropic()
            
        elif api_type == "openai":
            from openai import OpenAI
            self.client = OpenAI()
        
        elif api_type == "azure":
            from openai import AzureOpenAI
            import os
            self.client = AzureOpenAI(
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
                azure_endpoint=azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
            )
            self.deployment = azure_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT")
            
        elif api_type == "huggingface":
            from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
            import torch
            
            print(f"Loading HuggingFace model: {model_name}")
            
            # Load model with flash_attention_2
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map=device,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                attn_implementation="flash_attention_2"
            )
            # Load PEFT adapter if specified
            if peft_adapter:
                try:
                    from peft import PeftModel
                    print(f"Loading PEFT adapter: {peft_adapter}")
                    model = PeftModel.from_pretrained(model, peft_adapter)
                    print("✓ PEFT adapter loaded")
                    try:
                        print("Merging adapter weights...")
                        model = model.merge_and_unload()
                    except Exception as e:
                        print(f"Could not merge adapter: {e}")
                    
                    model.eval()                    
                    # Update model_name to reflect adapter
                    self.model_name = f"{model_name} + {peft_adapter}"
                except ImportError:
                    raise ImportError(
                        "PEFT library not installed. Install with: pip install peft"
                    )
                except Exception as e:
                    print(f"Warning: Failed to load PEFT adapter: {e}")
                    print("Continuing with base model only")            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # Fix missing pad_token for batching
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
                print("✓ Set pad_token to eos_token for batching")
            
            # Create pipeline with pre-loaded model
            self.pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer
            )
            
            print("✓ Model loaded with flash_attention_2")
        else:
            raise ValueError(f"Unknown API type: {api_type}")
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate single response"""
        if self.api_type == "anthropic":
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
            
        elif self.api_type in ["openai", "azure"]:
            model_or_deployment = self.deployment if self.api_type == "azure" else self.model_name
            response = self.client.chat.completions.create(
                model=model_or_deployment,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
            
        elif self.api_type == "huggingface":
            messages = [{"role": "user", "content": prompt}]
            
            gen_kwargs = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0,
                "return_full_text": False,
                "pad_token_id": self.pipe.tokenizer.pad_token_id
            }
            
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            
            output = self.pipe(messages, **gen_kwargs)
            return output[0]["generated_text"]
    
    def generate_batch(self, prompts: list, temperature: float = 0.7, 
                       max_tokens: int = 500) -> list:
        """Generate batch of responses (optimized for HuggingFace, sequential fallback)"""
        if self.api_type == "huggingface":
            messages_batch = [[{"role": "user", "content": p}] for p in prompts]
            
            gen_kwargs = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0,
                "return_full_text": False,
                "batch_size": self.batch_size,
                "pad_token_id": self.pipe.tokenizer.pad_token_id
            }
            
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            
            outputs = self.pipe(messages_batch, **gen_kwargs)
            return [o[0]["generated_text"] for o in outputs]
        else:
            # Fallback: sequential generation for API models
            from tqdm import tqdm
            return [self.generate(p, temperature, max_tokens) 
                    for p in tqdm(prompts, desc="Generating")]


class TofuEvalTester:
    """Main testing class for TofuEval benchmark"""
    
    def __init__(self, model: ModelWrapper, dataset: TofuEvalDataset):
        self.model = model
        self.dataset = dataset
    
    def parse_evaluation_response(self, response_text: str) -> Dict:
        """Parse evaluation response with robust JSON extraction"""
        
        # Try direct JSON parse first
        try:
            return json.loads(response_text)
        except:
            pass
        
        # Extract JSON from markdown code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Extract first JSON object
        json_match = re.search(r'\{.*?\}', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except:
                pass
        
        # Fallback: parse manually
        return {
            "overall_consistent": "inconsistent" not in response_text.lower() and "false" not in response_text.lower(),
            "inconsistencies": [],
            "parse_error": True
        }
    
    def generate_summaries_only(self, dataset_name: str, split: str, 
                                max_samples: int = None) -> Dict:
        """
        Phase 1: Generate summaries only (no evaluation)
        Returns summaries that can be saved and evaluated later
        """
        print(f"\n{'='*60}")
        print(f"GENERATE SUMMARIES ONLY: {dataset_name} ({split})")
        print(f"{'='*60}\n")
        
        # Load annotations and dialogues
        annotations = self.dataset.load_data(dataset_name, split)
        dialogues = self.dataset.load_source_dialogues(dataset_name, split)
        unique_tasks = annotations[['doc_id', 'topic']].drop_duplicates()
        
        if max_samples:
            unique_tasks = unique_tasks.head(max_samples)
        
        # Prepare generation tasks
        gen_prompts = []
        valid_tasks = []
        
        for idx, row in unique_tasks.iterrows():
            doc_id, topic = row['doc_id'], row['topic']
            
            if doc_id not in dialogues:
                print(f"Warning: doc_id '{doc_id}' not found, skipping...")
                continue
            
            dialogue = dialogues[doc_id]
            
            prompt = f"""Given the following dialogue and a specific topic, generate a concise summary that focuses ONLY on the given topic.

Topic: {topic}

Dialogue:
{dialogue}

Generate a summary that:
1. Focuses exclusively on the given topic
2. Only includes information actually present in the dialogue
3. Does not add external knowledge or assumptions
4. Is concise (2-4 sentences)

Summary:"""
            
            gen_prompts.append(prompt)
            valid_tasks.append({'doc_id': doc_id, 'topic': topic, 'dialogue': dialogue})
        
        # Batch generate summaries
        print(f"\nGenerating {len(gen_prompts)} summaries...")
        print(f"Model: {self.model.model_name}")
        if self.model.api_type == 'huggingface':
            print(f"Batch size: {self.model.batch_size}")
        
        summaries = self.model.generate_batch(gen_prompts, temperature=0.7, max_tokens=500)
        print(f"✓ Generated {len(summaries)} summaries")
        
        # Package results
        result = {
            'model': self.model.model_name,
            'api_type': self.model.api_type,
            'dataset': dataset_name,
            'split': split,
            'summaries': []
        }
        
        for task, summary in zip(valid_tasks, summaries):
            result['summaries'].append({
                'doc_id': task['doc_id'],
                'topic': task['topic'],
                'dialogue': task['dialogue'],
                'summary': summary
            })
        
        return result
    
    def evaluate_summaries(self, summaries_data: Dict, evaluator_model, 
                          eval_runs: int = 3) -> Dict:
        """
        Phase 2: Evaluate pre-generated summaries
        Takes output from generate_summaries_only()
        """
        print(f"\n{'='*60}")
        print(f"EVALUATE SUMMARIES: {summaries_data['dataset']} ({summaries_data['split']})")
        print(f"{'='*60}\n")
        
        print(f"Loaded {len(summaries_data['summaries'])} summaries from {summaries_data['model']}")
        
        # Prepare evaluation prompts
        eval_prompts = []
        eval_indices = []
        
        for i, item in enumerate(summaries_data['summaries']):
            eval_prompt = f"""Evaluate if this summary is factually consistent with the dialogue.

Dialogue:
{item['dialogue']}

Summary:
{item['summary']}

Return ONLY a JSON object with this exact format:
{{
  "overall_consistent": true,
  "inconsistencies": []
}}

Set "overall_consistent" to false if there are any factual errors, and list them in "inconsistencies".

JSON:"""
            
            for run in range(eval_runs):
                eval_prompts.append(eval_prompt)
                eval_indices.append(i)
        
        # Batch evaluate
        print(f"\nEvaluating {len(eval_prompts)} times ({len(summaries_data['summaries'])} summaries × {eval_runs} runs)...")
        print(f"Evaluator: {evaluator_model.model_name}")
        if evaluator_model.api_type == 'huggingface':
            print(f"Batch size: {evaluator_model.batch_size}")
        
        eval_responses = evaluator_model.generate_batch(eval_prompts, temperature=0.0, max_tokens=1000)
        print(f"✓ Completed {len(eval_responses)} evaluations")
        
        # Parse and aggregate
        print(f"\nCalculating metrics...")
        
        summary_evals = [[] for _ in range(len(summaries_data['summaries']))]
        parse_errors = 0
        
        for idx, response in zip(eval_indices, eval_responses):
            try:
                parsed = self.parse_evaluation_response(response)
                summary_evals[idx].append(parsed)
                if parsed.get("parse_error"):
                    parse_errors += 1
            except Exception as e:
                print(f"Parse error: {e}")
                summary_evals[idx].append({"overall_consistent": True, "parse_error": True})
                parse_errors += 1
        
        if parse_errors > 0:
            print(f"Warning: {parse_errors} evaluation responses had parse errors")
        
        # Build results
        results = {
            'dataset': summaries_data['dataset'],
            'split': summaries_data['split'],
            'model': summaries_data['model'],
            'evaluator': evaluator_model.model_name,
            'samples': []
        }
        
        for item, evals in zip(summaries_data['summaries'], summary_evals):
            votes = [e.get("overall_consistent", True) for e in evals]
            consistent = sum(votes) > len(votes) / 2
            
            if len(votes) > 1:
                agreement = sum(1 for i in range(len(votes)-1) if votes[i] == votes[i+1]) / (len(votes) - 1)
            else:
                agreement = 1.0
            
            results['samples'].append({
                'doc_id': item['doc_id'],
                'topic': item['topic'],
                'summary': item['summary'],
                'evaluation': {
                    'overall_consistent': consistent,
                    'num_runs': len(evals),
                    'votes': votes,
                    'self_agreement': agreement
                }
            })
        
        # Calculate statistics
        total = len(results['samples'])
        if total > 0:
            consistent_count = sum(1 for s in results['samples'] 
                                  if s['evaluation']['overall_consistent'])
            agreements = [s['evaluation']['self_agreement'] for s in results['samples']]
            
            results['summary_statistics'] = {
                'total_samples': total,
                'consistent_summaries': consistent_count,
                'inconsistent_summaries': total - consistent_count,
                'consistency_rate': consistent_count / total,
                'error_rate': 1 - (consistent_count / total),
                'avg_self_agreement': sum(agreements) / len(agreements)
            }
        
        return results
    
    def test_from_scratch(self, dataset_name: str, split: str, max_samples: int = None, 
                          evaluator_model = None, eval_runs: int = 3) -> Dict:
        """
        Full pipeline: Generate summaries AND evaluate them (original workflow)
        """
        
        # Phase 1: Generate summaries
        summaries_data = self.generate_summaries_only(dataset_name, split, max_samples)
        
        # Phase 2: Evaluate summaries
        if evaluator_model is None:
            evaluator_model = self.model
        
        results = self.evaluate_summaries(summaries_data, evaluator_model, eval_runs)
        
        return results
    
    def analyze_annotations(self, dataset_name: str, split: str, 
                           max_samples: int = None) -> Dict:
        """
        Analyze pre-existing TofuEval annotations
        Shows what LLMs hallucinated in the benchmark
        """
        print(f"\nAnalyzing TofuEval annotations: {dataset_name} ({split})")
        
        data = self.dataset.load_data(dataset_name, split)
        
        if max_samples:
            data = data.head(max_samples)
        
        # Calculate statistics
        total_sentences = len(data)
        inconsistent_sentences = len(data[data['sent_label'] == 'inconsistent'])
        
        # Calculate error rate by model
        model_stats = data.groupby('model_name').agg({
            'sent_label': lambda x: (x == 'inconsistent').sum() / len(x)
        }).rename(columns={'sent_label': 'error_rate'})
        
        # Calculate error rate by topic type (if available)
        if 'topic' in data.columns:
            topic_stats = data.groupby('topic').agg({
                'sent_label': lambda x: (x == 'inconsistent').sum() / len(x)
            }).rename(columns={'sent_label': 'error_rate'})
        else:
            topic_stats = None
        
        # Get sample inconsistent sentences
        inconsistent_samples = data[data['sent_label'] == 'inconsistent'].head(10)
        
        results = {
            'dataset': dataset_name,
            'split': split,
            'total_sentences': total_sentences,
            'inconsistent_sentences': inconsistent_sentences,
            'overall_error_rate': inconsistent_sentences / total_sentences if total_sentences > 0 else 0,
            'error_rate_by_model': model_stats.to_dict()['error_rate'],
            'sample_errors': []
        }
        
        if topic_stats is not None:
            results['error_rate_by_topic'] = topic_stats.to_dict()['error_rate']
        
        # Add sample errors
        for _, row in inconsistent_samples.iterrows():
            results['sample_errors'].append({
                'model': row['model_name'],
                'topic': row.get('topic', 'N/A'),
                'sentence': row['summ_sent'],
                'explanation': row.get('explanation', 'N/A')
            })
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Test models on TofuEval benchmark for topic-focused dialogue summarization"
    )
    
    # Mode selection
    parser.add_argument("--mode", type=str, default="analyze",
                       choices=["analyze", "generate"],
                       help="analyze: examine existing annotations, generate: create new summaries")
    
    # Two-phase workflow options
    parser.add_argument("--generate-only", action="store_true",
                       help="Only generate summaries without evaluation (saves to file)")
    parser.add_argument("--evaluate-summaries", type=str, default=None,
                       help="Path to summaries file to evaluate (skips generation)")
    
    # Dataset selection
    parser.add_argument("--dataset", type=str, default="all",
                       choices=["all", "mediasum", "meetingbank"],
                       help="Which dataset to test")
    parser.add_argument("--split", type=str, default="all",
                       choices=["all", "dev", "test"],
                       help="Which split to test")
    
    # Download option
    parser.add_argument("--download", action="store_true",
                       help="Download TofuEval annotation files")
    
    # Model configuration
    parser.add_argument("--model", type=str, default="claude-3-5-sonnet-20241022",
                       help="Model name/ID")
    parser.add_argument("--api-type", type=str, default="anthropic",
                       choices=["anthropic", "openai", "azure", "huggingface"],
                       help="API type to use")
    
    # Azure OpenAI specific
    parser.add_argument("--azure-endpoint", type=str, default=None,
                       help="Azure OpenAI endpoint URL")
    parser.add_argument("--azure-deployment", type=str, default=None,
                       help="Azure OpenAI deployment name")
    
    # HuggingFace specific options
    parser.add_argument("--batch-size", type=int, default=4,
                       help="Batch size for HuggingFace models (default: 4)")
    parser.add_argument("--peft-adapter", type=str, default=None,
                       help="Path to PEFT adapter (LoRA, etc.) for HuggingFace models")
    parser.add_argument("--evaluator-peft-adapter", type=str, default=None,
                       help="Path to PEFT adapter for evaluator if different")    
    parser.add_argument("--device", type=str, default="auto",
                       help="Device for HuggingFace models: 'auto', 'cuda', 'cpu'")
    
    # Evaluator options
    parser.add_argument("--evaluator", type=str, default=None,
                       help="Separate evaluator model (optional, defaults to generator)")
    parser.add_argument("--evaluator-api-type", type=str, default=None,
                       help="API type for evaluator if different from generator")
    parser.add_argument("--evaluator-azure-endpoint", type=str, default=None,
                       help="Azure endpoint for evaluator if different")
    parser.add_argument("--evaluator-azure-deployment", type=str, default=None,
                       help="Azure deployment for evaluator if different")
    
    # Evaluation configuration
    parser.add_argument("--eval-runs", type=int, default=3,
                       help="Number of evaluation runs per sample (default: 3)")
    
    # Other options
    parser.add_argument("--max-samples", type=int, default=None,
                       help="Limit number of samples to process")
    parser.add_argument("--output", type=str, default="tofueval_results.json",
                       help="Output file for results")
    parser.add_argument("--summaries-output", type=str, default="tofueval_summaries.json",
                       help="Output file for summaries (when using --generate-only)")
    parser.add_argument("--data-dir", type=str, default="./tofueval_data",
                       help="Directory for data files")
    
    args = parser.parse_args()
    
    # Initialize dataset handler
    dataset = TofuEvalDataset(args.data_dir)
    
    # Download if requested
    if args.download:
        print("Downloading TofuEval annotation files...")
        dataset.download_dataset(args.dataset, args.split)
        print("✓ Download complete\n")
    
    # Determine which datasets and splits to process
    datasets = ["mediasum", "meetingbank"] if args.dataset == "all" else [args.dataset]
    splits = ["dev", "test"] if args.split == "all" else [args.split]
    
    # ========== PHASE 2 ONLY: Evaluate existing summaries ==========
    if args.evaluate_summaries:
        print(f"\n{'='*60}")
        print("EVALUATION MODE: Evaluating pre-generated summaries")
        print(f"{'='*60}\n")
        
        # Load summaries
        print(f"Loading summaries from {args.evaluate_summaries}...")
        with open(args.evaluate_summaries, 'r') as f:
            summaries_data = json.load(f)
        
        # Initialize evaluator
        print("\nInitializing evaluator...")
        evaluator_api = args.evaluator_api_type or args.api_type
        evaluator_model_name = args.evaluator or args.model
        
        evaluator = ModelWrapper(
            evaluator_model_name,
            api_type=evaluator_api,
            batch_size=args.batch_size,
            device=args.device,
            azure_endpoint=args.evaluator_azure_endpoint or args.azure_endpoint,
            azure_deployment=args.evaluator_azure_deployment or args.azure_deployment,
            peft_adapter=args.evaluator_peft_adapter or args.peft_adapter
        )
        
        tester = TofuEvalTester(None, dataset)
        
        # Evaluate
        if isinstance(summaries_data, list):
            # Multiple datasets/splits
            all_results = {'mode': 'evaluate', 'datasets': {}}
            for summ_data in summaries_data:
                results = tester.evaluate_summaries(summ_data, evaluator, args.eval_runs)
                ds_name = summ_data['dataset']
                sp_name = summ_data['split']
                if ds_name not in all_results['datasets']:
                    all_results['datasets'][ds_name] = {}
                all_results['datasets'][ds_name][sp_name] = results
                
                # Print results
                if 'summary_statistics' in results:
                    print_results(results, ds_name, sp_name)
            
            results_to_save = all_results
        else:
            # Single dataset/split
            results = tester.evaluate_summaries(summaries_data, evaluator, args.eval_runs)
            
            # Print results
            if 'summary_statistics' in results:
                print_results(results, summaries_data['dataset'], summaries_data['split'])
            
            results_to_save = {'mode': 'evaluate', 'results': results}
        
        # Save
        with open(args.output, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        print(f"\n✓ Results saved to {args.output}")
        return
    
    # ========== PHASE 1 ONLY: Generate summaries ==========
    if args.generate_only:
        print(f"\n{'='*60}")
        print("GENERATION MODE: Creating summaries only")
        print(f"{'='*60}\n")
        
        # Initialize model
        print("Initializing model...")
        model = ModelWrapper(
            args.model,
            api_type=args.api_type,
            batch_size=args.batch_size,
            device=args.device,
            azure_endpoint=args.azure_endpoint,
            azure_deployment=args.azure_deployment,
            peft_adapter=args.peft_adapter
        )
        
        tester = TofuEvalTester(model, dataset)
        
        # Generate summaries for all requested datasets/splits
        all_summaries = []
        
        for dataset_name in datasets:
            for split_name in splits:
                try:
                    summaries = tester.generate_summaries_only(
                        dataset_name, split_name, args.max_samples
                    )
                    all_summaries.append(summaries)
                except Exception as e:
                    print(f"Error generating summaries for {dataset_name} ({split_name}): {e}")
                    import traceback
                    traceback.print_exc()
        
        # Save summaries
        with open(args.summaries_output, 'w') as f:
            json.dump(all_summaries if len(all_summaries) > 1 else all_summaries[0], 
                     f, indent=2)
        print(f"\n✓ Summaries saved to {args.summaries_output}")
        print(f"\nTo evaluate these summaries later, run:")
        print(f"  python tofueval_test.py --evaluate-summaries {args.summaries_output}")
        return
    
    # ========== FULL WORKFLOW: Generate + Evaluate (or Analyze) ==========
    if args.mode == "generate":
        print("\nInitializing models...")
        model = ModelWrapper(
            args.model,
            api_type=args.api_type,
            batch_size=args.batch_size,
            device=args.device,
            azure_endpoint=args.azure_endpoint,
            azure_deployment=args.azure_deployment,
            peft_adapter=args.peft_adapter
        )
        
        # Initialize evaluator
        if args.evaluator:
            evaluator_api = args.evaluator_api_type or args.api_type
            evaluator = ModelWrapper(
                args.evaluator,
                api_type=evaluator_api,
                batch_size=args.batch_size,
                device=args.device,
                azure_endpoint=args.evaluator_azure_endpoint or args.azure_endpoint,
                azure_deployment=args.evaluator_azure_deployment or args.azure_deployment,
                peft_adapter=args.evaluator_peft_adapter or args.peft_adapter
            )
        else:
            evaluator = model
        
        tester = TofuEvalTester(model, dataset)
    else:
        tester = TofuEvalTester(None, dataset)
    
    # Run analysis/testing
    results = {
        'model': args.model if args.mode == "generate" else "N/A",
        'mode': args.mode,
        'datasets': {}
    }
    
    for dataset_name in datasets:
        results['datasets'][dataset_name] = {}
        
        for split_name in splits:
            print(f"\n{'='*60}")
            print(f"Processing: {dataset_name} ({split_name})")
            print(f"{'='*60}")
            
            try:
                if args.mode == "analyze":
                    analysis = tester.analyze_annotations(
                        dataset_name, split_name, args.max_samples
                    )
                    results['datasets'][dataset_name][split_name] = analysis
                    print_analysis_results(analysis)
                
                else:  # generate mode
                    test_results = tester.test_from_scratch(
                        dataset_name,
                        split_name,
                        args.max_samples,
                        evaluator_model=evaluator,
                        eval_runs=args.eval_runs
                    )
                    results['datasets'][dataset_name][split_name] = test_results
                    
                    if 'summary_statistics' in test_results:
                        print_results(test_results, dataset_name, split_name)
                    
            except FileNotFoundError as e:
                print(f"Error: {e}")
                print("Run with --download flag to download the dataset")
            except Exception as e:
                print(f"Error processing {dataset_name} ({split_name}): {e}")
                import traceback
                traceback.print_exc()
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {args.output}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"\nTofuEval tests factual consistency in topic-focused dialogue summarization.")
    print(f"Lower error rates indicate more factually consistent summaries.")
    
    if args.mode == "analyze":
        print(f"\nMode: Analysis of existing LLM-generated summaries")
    else:
        print(f"\nMode: Generate new summaries and evaluate")
        print(f"Model: {args.model}")
        print(f"Evaluator: {evaluator.model_name}")


def print_results(stats_dict, dataset_name, split_name):
    """Helper to print results consistently"""
    stats = stats_dict['summary_statistics']
    print(f"\n{'='*60}")
    print(f"RESULTS: {dataset_name} ({split_name})")
    print(f"{'='*60}")
    print(f"Total samples: {stats['total_samples']}")
    print(f"Consistent summaries: {stats['consistent_summaries']}")
    print(f"Inconsistent summaries: {stats['inconsistent_summaries']}")
    print(f"Consistency rate: {stats['consistency_rate']:.2%}")
    print(f"Error rate: {stats['error_rate']:.2%}")
    
    if 'avg_self_agreement' in stats:
        print(f"Average self-agreement: {stats['avg_self_agreement']:.3f}")
    
    print(f"\nInterpretation:")
    error_rate = stats['error_rate']
    if error_rate < 0.1:
        print("  ⭐⭐⭐ Excellent - Minimal hallucinations")
    elif error_rate < 0.2:
        print("  ⭐⭐ Good - Acceptable hallucination rate")
    elif error_rate < 0.3:
        print("  ⭐ Moderate - Some hallucination issues")
    else:
        print("  ❌ Poor - Significant hallucination problems")


def print_analysis_results(analysis):
    """Helper to print analysis results"""
    print(f"\nResults:")
    print(f"Total sentences: {analysis['total_sentences']}")
    print(f"Inconsistent sentences: {analysis['inconsistent_sentences']}")
    print(f"Overall error rate: {analysis['overall_error_rate']:.2%}")
    
    print(f"\nError rate by model:")
    for model_name, error_rate in sorted(
        analysis['error_rate_by_model'].items(),
        key=lambda x: x[1]
    ):
        print(f"  {model_name}: {error_rate:.2%}")
    
    if 'error_rate_by_topic' in analysis:
        print(f"\nTop 5 problematic topics:")
        topic_errors = sorted(
            analysis['error_rate_by_topic'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        for topic, error_rate in topic_errors:
            print(f"  {topic[:50]}: {error_rate:.2%}")
    
    print(f"\nSample errors:")
    for i, error in enumerate(analysis['sample_errors'][:3], 1):
        print(f"\n{i}. Model: {error['model']}")
        print(f"   Topic: {error['topic']}")
        print(f"   Sentence: {error['sentence'][:100]}...")
        if error['explanation'] != 'N/A':
            print(f"   Explanation: {error['explanation'][:100]}...")


if __name__ == "__main__":
    main()
