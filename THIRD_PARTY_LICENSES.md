# Third-party licenses and dataset terms

This project downloads or uses third-party code, model weights, and datasets. The table summarizes the upstream notices identified for the resources listed in the project documentation. It is not a replacement for each linked license or terms page; review the current upstream terms before redistributing any code, weights, images, annotations, or generated outputs.

## Software and model resources

| Resource | Upstream license or terms | Notes |
| --- | --- | --- |
| Salesforce BLIP code and checkpoints | [BLIP LICENSE.txt](https://github.com/salesforce/BLIP/blob/main/LICENSE.txt) (BSD 3-Clause) | The code license and checkpoint terms can differ. Keep the upstream notice with redistributed code; check the source page for each checkpoint before redistributing weights. |
| Salesforce LAVIS | [LAVIS LICENSE.txt](https://github.com/salesforce/LAVIS/blob/main/LICENSE.txt) (BSD 3-Clause) | Applies to the LAVIS software. Pretrained model weights and their training data have their own sources and terms. |
| OpenAI CLIP code and ViT-B/32 | [CLIP LICENSE](https://github.com/openai/CLIP/blob/main/LICENSE) (MIT) | Preserve the copyright and license notice when redistributing substantial portions. |
| `sentence-transformers/all-MiniLM-L6-v2` | [Hugging Face model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0) | The model repository identifies its license as Apache-2.0. |
| `google-bert/bert-base-uncased` and `bert-base-cased` | [BERT model repository license](https://huggingface.co/google-bert/bert-base-uncased/blob/main/LICENSE) (Apache-2.0) | Check the corresponding repository notice for each downloaded variant. |
| `microsoft/Florence-2-large` and `microsoft/Florence-2-large-ft` | [Florence-2-large model card](https://huggingface.co/microsoft/Florence-2-large) and [Florence-2-large-ft model card](https://huggingface.co/microsoft/Florence-2-large-ft) (MIT) | The model repositories identify MIT licensing. The code uses `trust_remote_code=True`; inspect the repository code at the pinned revision before execution. |
| `microsoft/git-large-coco` | [GIT model card](https://huggingface.co/microsoft/git-large-coco) (MIT) | The model card notes that it was written by Hugging Face because the releasing team did not provide one. |
| `nlpconnect/vit-gpt2-image-captioning` | [Model card](https://huggingface.co/nlpconnect/vit-gpt2-image-captioning) (Apache-2.0) | Follow the notice in the model repository when using or redistributing its weights. |
| Stable Diffusion v1.4 | [CompVis model card](https://huggingface.co/CompVis/stable-diffusion-v1-4) and [CreativeML OpenRAIL-M license](https://huggingface.co/spaces/CompVis/stable-diffusion-license) | Access is gated by acceptance of the license. It includes use-based restrictions. Users are responsible for generated outputs; redistribution of weights or use as a service carries additional notice and restriction requirements. Read the full license before use. |
| CleverHans code included under `RADAR-Guard/Web/cleverhans/` | [Bundled LICENSE](RADAR-Guard/Web/cleverhans/LICENSE) (MIT) | Retain the bundled notice when redistributing this code. |

## Datasets and images

| Resource | Upstream license or terms | Notes |
| --- | --- | --- |
| COCO annotations and website | [COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm) (CC BY 4.0 for annotations and website) | Attribute the COCO Consortium as required by CC BY 4.0. COCO software has a separate BSD-style notice on the terms page. |
| COCO images, including images used by VQAv2 | [COCO image terms](https://cocodataset.org/dataset/termsofuse.htm#images) and [Flickr Terms of Use](https://www.flickr.com/terms/) | The COCO Consortium states it does not own the images. Copyright remains with the original rights holders; users are responsible for complying with Flickr terms and applicable rights. Do not assume the annotations' CC BY license covers the images. |
| VQAv2 questions and annotations | [VQA Terms of Use](https://visualqa.org/terms.html) (CC BY 4.0 for annotations) | Downloading the dataset constitutes agreement to the VQA terms shown on its [download page](https://visualqa.org/download.html). VQAv2 image files are COCO images and remain subject to COCO/Flickr image terms. |
| Project experiment images and generated target images | Source terms above | The repo's experiment images may contain COCO source images or Stable Diffusion outputs. Retaining a copy in a private project repository does not grant broader redistribution rights. Review source and model terms before making the repository public. |

## Generated images

Stable Diffusion v1.4 outputs are subject to the CreativeML OpenRAIL-M restrictions and applicable law. The model authors do not claim ownership of generated outputs in the model card, but users remain responsible for how outputs are used. This does not clear rights in prompts, recognizable people, trademarks, or source images, and it does not override any separate restrictions that apply to the model, dataset, or output.

## Before redistribution

- Keep copyright, license, and attribution notices required by upstream licenses.
- Do not redistribute COCO image files as though they were licensed by CC BY 4.0; the CC BY statement applies to annotations and the website, while image copyright belongs to original rights holders.
- Do not redistribute gated Stable Diffusion weights or outputs without checking the full current CreativeML OpenRAIL-M terms and their notice requirements.
- Check each pretrained checkpoint's own repository and pinned revision. A software repository license does not automatically establish identical rights for every model weight or training dataset.
