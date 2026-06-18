import os
import logging
import json
from state import AgentState
from agent import run_agent_loop
from generator import generate_structured_discharge_summary
from learning.reviewer import simulate_clinician_review
from learning.memory import ClinicianMemoryStore, normalized_edit_distance

logger = logging.getLogger("discharge_agent.eval")

def run_evaluation():
    """
    Runs an evaluation loop across 3 iterations on synthetic patient data.
    Measures and outputs the change in normalized edit distance (Burden Reduction).
    """
    patient_dirs = [
        os.path.abspath("data/patient_001"),
        os.path.abspath("data/patient_002")
    ]
    
    # 1. Ensure test data is generated
    if not all(os.path.exists(d) for d in patient_dirs):
        print("Synthetic test data folders not found. Automatically generating them...")
        try:
            from generate_test_data import generate_all_synthetic_data
            generate_all_synthetic_data()
        except ImportError:
            print("ERROR: Could not import generate_test_data module. Please ensure generate_test_data.py is created.")
            return
            
    memory_store = ClinicianMemoryStore()
    memory_store.clear()  # Start with a fresh memory store
    
    patients = [
        {"id": "patient_001", "dir": os.path.abspath("data/patient_001")},
        {"id": "patient_002", "dir": os.path.abspath("data/patient_002")}
    ]
    
    curve = []
    
    for iteration in range(1, 4):
        print(f"\n" + "="*60)
        print(f" STARTING EVALUATION ITERATION {iteration} / 3")
        print("="*60)
        
        # Load memory guidelines
        preferences = memory_store.get_preference_prompt()
        if preferences:
            print("Active Attending Clinician Guidelines in Prompt context:")
            print(preferences)
        else:
            print("No custom clinician guidelines (Cold Start Baseline)")
            
        distances = []
        
        for p in patients:
            print(f"\n>>> Running agent loop for patient: {p['id']}...")
            
            # Setup fresh state with current learning context
            state = AgentState(
                patient_id=p['id'],
                patient_dir=p['dir'],
                max_iterations=10,
                learning_context=preferences
            )
            
            # Discover files
            state.source_files = [f for f in os.listdir(p['dir']) if f.endswith(".pdf")]
            
            # Run loop
            final_state = run_agent_loop(state)
            
            # Compile draft
            summary = generate_structured_discharge_summary(final_state)
            
            # Simulate clinician edit
            print(f"Simulating clinician review correction policy on {p['id']}...")
            edited_summary = simulate_clinician_review(summary)
            
            # Compute normalized edit distance
            orig_json = summary.model_dump_json()
            edit_json = edited_summary.model_dump_json()
            
            dist = normalized_edit_distance(orig_json, edit_json)
            distances.append(dist)
            reward = 1.0 - dist
            print(f"Patient {p['id']}: Edit Distance = {dist:.4f} | Reward = {reward:.4f}")
            
            # Save original and edited versions for reference
            out_dir = os.path.abspath("output_eval")
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f"{p['id']}_iter{iteration}_draft.json"), "w") as f:
                json.dump(summary.model_dump(), f, indent=2)
            with open(os.path.join(out_dir, f"{p['id']}_iter{iteration}_edited.json"), "w") as f:
                json.dump(edited_summary.model_dump(), f, indent=2)
                
            # If iteration is 1 or 2, extract clinician feedback to memory
            if iteration < 3:
                print("Extracting clinical guidelines from corrections...")
                memory_store.extract_and_store_preferences(summary, edited_summary)
                
        avg_dist = sum(distances) / len(distances)
        avg_reward = 1.0 - avg_dist
        curve.append(avg_dist)
        print(f"\n>>> Iteration {iteration} Average Edit Distance: {avg_dist:.4f} (Burden Reward: {avg_reward:.4f})")
        
    # Output final learning curve report
    print("\n" + "="*60)
    print(" PART 2: LEARNING EVALUATION SUMMARY")
    print("="*60)
    print("Iteration  |  Average Edit Distance  |  Clinician Burden Reduction")
    print("-" * 60)
    for i, dist in enumerate(curve):
        burden_reduction = (curve[0] - dist) / curve[0] * 100 if curve[0] > 0 else 0.0
        print(f"    {i+1}      |          {dist:.4f}         |            {burden_reduction:.1f}%")
    print("="*60)
    
    # Save the learning curve graph data
    with open("learning_curve.json", "w") as f:
        json.dump({
            "curve": curve,
            "preferences_learned": memory_store.preferences
        }, f, indent=2)
    print("Saved learning curve details to learning_curve.json")
    print("="*60 + "\n")
