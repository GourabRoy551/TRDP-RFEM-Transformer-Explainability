# BERT embeddings and attention

We traced the input embeddings and then looked inside the attention block. A large attention weight can multiply a small value vector. The norm-weighted ranking measures the size of the transformed contribution after combining heads.

| Step | Analysis |
|---|---|
| [A](src/expA_identity.py) | Check the reconstruction against BERT. |
| [B](src/expB_embedding.py) | Separate word, position and segment embeddings. |
| [C](src/expC_norms.py) | Compare attention weights with contribution norms. |
| [D](src/expD_eval.py) | Evaluate the norm-weighted ranking. |
| [E](src/expE_s9_walkthrough.py) | Trace one example, S9, in detail. |

The same code covers SST-2 and AG News.

In the [prepared workspace](../../../docs/reproducibility.md), open `RFEM_BERT_explanation_study/bert_rfem_agnews/03_bert_embedding/`. Check the two datasets and baseline runs before the paired analysis.

[Browse the plots, tables and full downloads](results/)
