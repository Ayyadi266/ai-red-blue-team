"""AI Red Team & Blue Team — isolated-lab security ML platform.

Package layout
--------------
common               paths, seeding, logging, config loading
datagen              Red-Team scenario simulators -> synthetic lab flow traces
module_a_redteam     AI-assisted scenario prioritization vs rule baseline (A)
module_b_data        data preparation, quality and leakage checks (B)
module_c_detection   supervised + unsupervised + PyTorch MLP detection (C)
module_d_soar        alert prioritization, playbooks, simulated actions (D)
module_e_adversarial adversarial examples + defense, before/after (E)
rl_experiment        tabular Q-learning triage agent (7.6)
second_framework_tf  TensorFlow/Keras mini-example (7.7)

Safety (section 3): all activity is confined to this synthetic, isolated lab.
No real target, no network action, no secrets. SOAR responses are simulated.
"""
__version__ = "1.0.0"
