"""Minimal NLSExplorer prediction example.

Downloads missing checkpoints on the first run, then prints the prediction
record for one sequence.
"""
from nlsexplorer import NLSExplorer

explorer = NLSExplorer.from_pretrained()
prediction = explorer.predict("MSSAKRRKKLSSSSKVR")[0]
print(prediction.to_dict())
