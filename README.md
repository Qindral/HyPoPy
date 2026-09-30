# HyPoPy
A simple yet useful tool to collect 2D geometric information out of segmented images via python.

Publication analysis is available through **Publication analysis** in `UI2.py`,
or `python publication_analysis.py --manifest publication/example_manifest.json --output HyPoPy_Results`.
See [the publication workflow, scientific definitions, and reproducibility guide](publication/PUBLICATION_WORKFLOW.md).
The example threshold is provisional and must be checked against the segmentation overlay.

"""Git"""
#Checkout and Update main:
git checkout main
git pull origin main


#VIM Commit Message Ending

Ins Esc :wq Enter #write and quit

#commit and push

Commit is saving locally (nice to have often as useful (needs a message))
Push is saving online (once per session)



#make new branches
git checkout main # activates main branch
git switch main # also possible

git branch snapshot # makes this new branch

git push origin snapshot # copies new branch to repo online

git push origin --all #saves all branches

#Merging
git mergetool #used to merge more easily when it comes to conflicts
https://meldmerge.org/
#History
https://www.gitkraken.com/download/windows64

git push origin --delete test_merge
