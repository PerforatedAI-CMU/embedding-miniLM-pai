# Prints the model exactly as the notebook builds it: all-MiniLM-L6-v2 after perforate_model with the notebook's
# PAI settings (dendrites on the two layer-5 FFN Linears, everything else tracked). print(model) on a
# SentenceTransformer only shows its three outer modules, so the inner BertModel is printed as well.
# Usage: python diagnostics/print_model.py              (open source PAI, as in the runs so far)
#        python diagnostics/print_model.py --pb         (with Perforated Backpropagation; needs: source ~/.pai_env)
import sys, torch
if "--pb" not in sys.argv:
    sys.modules["perforatedbp"] = None   # makes `import perforatedbp` fail, so PAI falls back to open source
from sentence_transformers import SentenceTransformer
from perforatedai import globals_perforatedai as GPA
from perforatedai import utils_perforatedai as UPA

model = SentenceTransformer("all-MiniLM-L6-v2")

# same values as the notebook's PAI setup cell
PERFORATE_IDS = [".0.model.encoder.layer.5.intermediate.dense", ".0.model.encoder.layer.5.output.dense"]
SAVE_NAME = "print_model_tmp"   # PAI writes a folder with this name; this script deletes it at the end
GPA.pc.set_device(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
GPA.pc.set_save_name(SAVE_NAME)
GPA.pc.set_module_names_to_perforate([])
GPA.pc.set_module_ids_to_perforate(PERFORATE_IDS)
GPA.pc.set_module_names_to_track(["LayerNorm", "Embedding"])
GPA.pc.set_module_ids_to_track(["." + n for n, m in model.named_modules()
                                if isinstance(m, torch.nn.Linear) and "." + n not in PERFORATE_IDS])
GPA.pc.set_output_dimensions([-1, -1, 0])
GPA.pc.set_configuration_confirmed(True)
GPA.pc.set_switch_mode(GPA.pc.DOING_HISTORY)
GPA.pc.set_testing_dendrite_capacity(False)
model = UPA.perforate_model(model, save_name=SAVE_NAME, maximizing_score=True, making_graphs=False)

print("\n===== print(model) =====")
print(model)
print("\n===== print(model[0].model) =====")
print(model[0].model)
print(f"\ntotal params: {sum(p.numel() for p in model.parameters()):,}")

import shutil
shutil.rmtree(SAVE_NAME, ignore_errors=True)
