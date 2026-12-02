# SQuAD 2.0 attribution and share-alike notice

This project provides an importer for adapting the Stanford Question Answering
Dataset v2.0 (SQuAD 2.0). Any generated Cranium task dataset derived from SQuAD 2.0
must retain the following attribution and license information.

**Source:** Stanford Question Answering Dataset v2.0 (SQuAD 2.0), created by Pranav
Rajpurkar, Robin Jia, and Percy Liang.

**Paper:** Pranav Rajpurkar, Robin Jia, and Percy Liang. 2018. “Know What You Don't
Know: Unanswerable Questions for SQuAD.” Proceedings of the 56th Annual Meeting of
the Association for Computational Linguistics (Volume 2: Short Papers).
<https://arxiv.org/abs/1806.03822>

**Dataset home:** <https://rajpurkar.github.io/SQuAD-explorer/>

**License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0):
<https://creativecommons.org/licenses/by-sa/4.0/>.

The importer transforms the source structure into Cranium task records, retains the
source answer spans, maps the `is_impossible` flag to the abstention label, adds a
Cranium answer/abstain instruction, selects examples deterministically, and adds
article-level leakage-group identifiers. Generated adapted datasets must indicate
these changes, preserve attribution, and be distributed under CC BY-SA 4.0 when the
license applies to the adapted material. Review the source license and your intended
redistribution/use before publishing a converted dataset.

The `provenance` object in each generated dataset records the exact local source-file
SHA-256, source file URL/name, source split, license, paper attribution, converter
version, sampling seed and transformation description.
