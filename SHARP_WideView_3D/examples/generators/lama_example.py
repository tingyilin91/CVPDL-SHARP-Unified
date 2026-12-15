"""生成模型外掛範例：用 LaMa 補圖（不需要另外下載模型，可用來確認外掛流程能跑通）。

執行：
    bash run_demo.sh --model examples/generators/lama_example.py input_photos/photo.jpg
結果會放在 outputs/<NAME>/<照片名稱>/。

外掛檔案需要提供：
    NAME                                   輸出資料夾名稱
    load() -> model                        載入模型（只在有照片需要生成時呼叫一次）
    fill(model, image, mask, prompt, strength) -> (H, W, 3) uint8
        image    (H, W, 3) uint8   要補的畫面
        mask     (H, W) bool       True = 要生成的區域；其他像素會被保留，不必自己處理
        prompt   str               流程提供的描述（背景延伸或物件補完兩種），不支援文字的模型可以忽略
        strength float             1.0 = 完全重畫；0.6 = 保留原本的大致內容只重畫紋理；不支援可以忽略
    unload(model)                          （選用）釋放 GPU 記憶體

「先擦掉物件再延伸背景、只在物件本體內補物件」的流程、調色與羽化、3D 融合都由主流程處理，
外掛只需要回答「這張圖的這個區域要補成什麼」。

接入 Diffusers 的 inpainting 模型時，大致寫法如下（以 AutoPipelineForInpainting 為例，未附權重）：

    import torch
    from diffusers import AutoPipelineForInpainting
    from PIL import Image
    import numpy as np

    NAME = "my_inpaint"

    def load():
        pipe = AutoPipelineForInpainting.from_pretrained("checkpoints/my-model", torch_dtype=torch.float16)
        return pipe.to("cuda")

    def fill(pipe, image, mask, prompt, strength):
        h, w = image.shape[:2]
        out = pipe(prompt=prompt, image=Image.fromarray(image), mask_image=Image.fromarray(mask.astype(np.uint8) * 255),
                   strength=strength, height=h // 8 * 8, width=w // 8 * 8,
                   generator=torch.Generator("cuda").manual_seed(0)).images[0]
        return np.asarray(out.resize((w, h)))

    def unload(pipe):
        del pipe
        torch.cuda.empty_cache()
"""
import numpy as np

import inpaint  # src/core/inpaint.py（主流程執行時已在 import 路徑上）

NAME = "lama_example"


def load():
    return None  # LaMa 在第一次呼叫時自動載入


def fill(model, image: np.ndarray, mask: np.ndarray, prompt: str, strength: float) -> np.ndarray:
    return inpaint.lama_inpaint(image, mask, max_side=max(image.shape[:2]))
