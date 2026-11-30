"""Write GuitarSet's chord annotations as .lab files, the form the scorer reads.

GuitarSet is 360 takes of one acoustic guitar, 183 minutes in all: six players, five styles and three chord
progressions, each played once as accompaniment (comp) and once as a solo over that accompaniment (solo).
Version 1.1.0, Zenodo record 3371780, CC BY 4.0, by Xi, Bittner, Pauwels, Ye and Bello (ISMIR 2018).
annotation.zip and audio_mono-pickup_mix.zip are unpacked in data/guitarset/, each in a folder of its own
name.

Every take's .jams file holds two chord annotations with the same chord changes and the same roots:
  leadsheet  the chords on the sheet the player read. Only maj, min, 7 and hdim7 appear.
  played     the chords worked out from the notes of the accompaniment, with the bass note and any note left
             out, such as D#:maj7/1 or A:(1,5)/1.
A solo take carries its accompaniment's chords in both, though only the solo is in its audio.

Writes labels/guitarset_leadsheet/<take>.lab and labels/guitarset_played/<take>.lab inside this repo.

Run it from the repo root. -I keeps Python from loading code out of the downloaded folders:
  python3 -I tools/score/guitarset_labels.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).absolute().parent.parent.parent
JAMS = REPO / "data/guitarset/annotation"


# The two chord annotations of one take as (start, end, label) rows: the lead sheet's, then the played chords.
# The played annotation is the one that names how it was made.
def chords_of(jams_path):
    chords = [a for a in json.loads(jams_path.read_text())["annotations"] if a["namespace"] == "chord"]
    leadsheet = [a for a in chords if not a["annotation_metadata"]["data_source"]]
    played = [a for a in chords if a["annotation_metadata"]["data_source"]]
    if len(leadsheet) != 1 or len(played) != 1: sys.exit(f"{jams_path.name} does not hold one lead sheet and one played chord annotation")
    return [[(row["time"], row["time"] + row["duration"], row["value"]) for row in a["data"]] for a in (leadsheet[0], played[0])]


if __name__ == "__main__":
    takes = sorted(JAMS.glob("*.jams"))
    if not takes: sys.exit(f"no .jams files in {JAMS}: unpack GuitarSet's annotation.zip there")
    folders = [REPO / "labels/guitarset_leadsheet", REPO / "labels/guitarset_played"]
    for folder in folders: folder.mkdir(parents=True, exist_ok=True)

    for take in takes:
        for folder, rows in zip(folders, chords_of(take)):
            (folder / f"{take.stem}.lab").write_text("".join(f"{start:.3f}\t{end:.3f}\t{label}\n" for start, end, label in rows))
    print(f"{len(takes)} takes written to {folders[0].relative_to(REPO)}/ and {folders[1].relative_to(REPO)}/")
