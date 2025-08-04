# ocr_watcher.py
import os
import time
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_doc_orientation_classify=True,
    use_doc_unwarping=True,
    use_textline_orientation=True)

watch_dir = "captures"
processed = set()

while True:
    for fname in os.listdir(watch_dir):
        if fname.endswith(".jpg") and fname not in processed:
            fpath = os.path.join(watch_dir, fname)
            print(f"\n🔍 Processing: {fpath}")
            result = ocr.predict(fpath)
            for line in result:
                print(line["rec_texts"])
            processed.add(fname)
    time.sleep(1)  # check for new images every second
