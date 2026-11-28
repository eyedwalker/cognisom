# Re-add ONLY this script's directory. Keeps -I's exclusion of cwd,
# PYTHONPATH and user-site, which is what guards against a module
# planted beside the untrusted download.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
