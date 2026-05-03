import json
import re

with open('olmoearth_zero_shot_unet_448.ipynb', 'r') as f:
    nb = json.load(f)

# Keep track of changes
changes_made = 0

for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    source = "".join(cell['source'])
    
    new_source = source
    
    # 1. Config updates
    if "NUM_CLASSES             = 1" in new_source:
        new_source = new_source.replace("NUM_CLASSES             = 1       # binary: BCE head outputs single logit", "NUM_CLASSES             = 2       # multi-class: CE head outputs 2 logits\nCLASS_WEIGHTS           = torch.tensor([1.0, 5.0])")
    
    # 2. Model definition
    if "class OlmoEarthUNetDecoder448" in new_source:
        new_source = new_source.replace("def __init__(self, embed_dim=768):", "def __init__(self, embed_dim=768, num_classes=2):")
        new_source = new_source.replace("self.head = nn.Conv2d(32, 1, kernel_size=1)", "self.head = nn.Conv2d(32, num_classes, kernel_size=1)")
        # Also fix the docstring mentioning `1`
        new_source = new_source.replace("Head       :  32→1    @ 448×448", "Head       :  32→2    @ 448×448")
        new_source = new_source.replace("Output: [B, 1,  448, 448]", "Output: [B, 2,  448, 448]")
        
    if "probe_test = OlmoEarthUNetDecoder448(EMBED_DIM)" in new_source:
        new_source = new_source.replace("probe_test = OlmoEarthUNetDecoder448(EMBED_DIM)", "probe_test = OlmoEarthUNetDecoder448(EMBED_DIM, NUM_CLASSES)")
        new_source = new_source.replace("assert out.shape == (2, 1, 448, 448)", "assert out.shape == (2, NUM_CLASSES, 448, 448)")

    if source != new_source:
        # Update the cell source
        cell['source'] = [line + ('\n' if i < len(new_source.split('\n')) - 1 else '') for i, line in enumerate(new_source.split('\n'))]
        changes_made += 1

with open('olmoearth_zero_shot_unet_448.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print(f"Applied changes to {changes_made} cells.")
