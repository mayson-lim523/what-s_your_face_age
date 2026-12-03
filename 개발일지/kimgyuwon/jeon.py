#전처리 코드

from PIL import Image
from pathlib import Path

#train/val/test가 분류된 파일
input_root = Path("/Users/gimgyuwon/Desktop/data2/division")

#출력 파일
output_root = Path("/Users/gimgyuwon/Desktop/data2/result")

#변환 가능 확장자 선택
extensions = {".jpg", ".jpeg", ".png", ".webp"}

#변환된 이미지 갯수 확인용 변수
count = 0

#입력 폴더의 모든 파일 및 하위 폴더 탐색
for image_path in input_root.rglob("*"):

    #파일이 확인되지 않으면 건너뛰는 코드
    if not image_path.is_file():
        continue

    #지정한 확장자가 아닐 경우 건너뛰는 코드
    if image_path.suffix.lower() not in extensions:
        continue

    #입력폴더 기준 경로 추출
    relative_path = image_path.relative_to(input_root)
    save_path = output_root / relative_path

    #출력 폴더 경로 추출
    save_path.parent.mkdir(parents=True, exist_ok=True)

    #저장에 필요한 폴더 생성
    with Image.open(image_path) as img:
        img = img.convert("RGB")                                #이미지를 RGB 3채널로 통일
        img = img.resize((224, 224), Image.Resampling.LANCZOS)  #모든 이미지를 224x224로 통일
        img.save(save_path)                                     #저장 경로의 폴더에 저장

    count += 1

print(f"변환 완료: {count}장")
