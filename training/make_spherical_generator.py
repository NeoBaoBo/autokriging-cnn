"""make_spherical_generator.py -- build a patched copy of the v10 generator that produces
spherical-only fields with the exact same parameter distributions and RNG stream.

The only behavioural change is the family: `rng.choice` is still called (so the random stream
and therefore every geometry parameter is drawn exactly as in the mixed dataset), and the
drawn family is then overridden to "Spherical".
"""
from pathlib import Path

SRC = Path(r"C:\kriging-cnn-paper\大修\重做实验\最终代码\random_field_generator.py")
DST = Path(r"C:\大论文\code\retrain_spherical\gen_spherical.py")

text = SRC.read_text(encoding="utf-8")

# 1) make the helper import resolvable from any working directory
old_imp = "from AutoKrigingNN import fibonacci_sphere, N_DIR"
new_imp = (
    'import sys\n'
    'sys.path.insert(0, r"C:\\kriging-cnn-paper\\大修\\重做实验\\最终代码")\n'
    "from AutoKrigingNN import fibonacci_sphere, N_DIR"
)
assert text.count(old_imp) == 1
text = text.replace(old_imp, new_imp, 1)

# 2) force the family after the parameter dict (keeps the RNG stream identical)
old_params = '''        "azimuth": azimuth, "dip": dip, "plunge": plunge,
    }'''
new_params = '''        "azimuth": azimuth, "dip": dip, "plunge": plunge,
    }
    params["model_type"] = "Spherical"   # forced: spherical-only dataset'''
assert text.count(old_params) == 1
text = text.replace(old_params, new_params, 1)

# 3) output directory and base seed for an independent new set of realizations
text = text.replace('default="synthetic_data_v10"', 'default="synthetic_data_sph"')
text = text.replace("gen_data(args.out_dir, args.n_samples, 4000, n_workers)",
                    "gen_data(args.out_dir, args.n_samples, 40000, n_workers)")

DST.write_text(text, encoding="utf-8")
print(f"written {DST}")
for marker in ['params["model_type"] = "Spherical"', "40000", "synthetic_data_sph"]:
    print(f"  contains {marker!r}: {marker in text}")
