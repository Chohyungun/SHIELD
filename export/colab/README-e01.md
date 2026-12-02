# E01 기준 모델 변환

이 문서는 Colab CPU에서 두 seed-0 보고 체크포인트를 변환한 E01 실행의 입력과 확인 절차를 기록한다. 재실행에는 별도로 보관한 `9e24178` 학습 스냅샷과 승인 파일, 해당 체크포인트와 서브셋이 필요하다. 변환 전에 깨끗한 코드 사본을 확인하고 체크포인트 파일과 두 sidecar, 내부 state SHA, config/data 식별자를 대조한다. 합성 시험은 실데이터, Drive, 폰을 사용하지 않는다.

1. **로컬 시험.** Python 3.11에서 `python -m pytest tests/export/e01 -q -m 'not resource_heavy'`를 실행한다. 공개 클론에서 고정 학습 코드가 필요한 시험은 건너뛴다. 그 시험까지 실행하려면 공개 Git 이력에 포함되지 않은 `9e24178`을 가진 별도 학습 체크아웃을 `E01_TRAINING_REPO`로 지정한다. fixture는 해당 커밋에서 코드만 복사하고 [파일별 SHA-256](../e01_training_pins.json)을 대조한다. 시험은 외부 네트워크를 차단하고 합성 자료와 무작위 초기화 가중치를 쓴다. Colab Python 버전 검사와 변환 제어는 대역으로 확인한다. 640² 무작위 YOLO의 실제 변환을 확인하는 별도 명령은 `python -m pytest tests/export/e01/test_job_convert.py -m resource_heavy -q`다.

2. **두 코드 묶음.** 변환 코드는 `python -m export.e01_bundle --repo <변환 checkout> --commit <검수한 전체 commit SHA> --out <새 경로>/<SHA>.tar`로 묶는다. Git에 커밋된 파일만 들어간다. 학습 코드는 `training.colab_entry snapshot`으로 만든 별도의 `9e24178` 원본 tar가 필요하다. 공개 체크아웃을 묶어도 이 tar를 재현할 수 없다. 노트북은 변환 묶음의 `EXPORT_SNAPSHOT.json`과 학습 묶음의 `SNAPSHOT.json`, 각 tar와 파일의 SHA-256을 확인한다. 포장하는 노트북의 실행 번호와 출력은 비워 둔다.

3. **노트북 매개변수.** `e01_convert.ipynb` 첫 코드 셀의 `DRIVE_WORK`, `EXPORT_COMMIT`, `EXPORT_TAR_SHA256`, `TRAINING_TAR_SHA256`, `APPROVAL_FILE`, `APPROVAL_SHA256`, `SUBSET_COMPLETE_SHA256`, `JOB_ID`를 검토 기록에서 채운다. TRAINING_COMMIT, SUBSET_ID, 4시간 예산, CPU, 대상 모델/선택 시드/장수는 고정이다. 실제 경로/값이나 셀 출력을 저장소에 저장하지 않는다. 코드/데이터/체크포인트 VM 루트는 Drive와 분리한다. `configs/local/realdata.yaml`은 이번 VM의 data/checkpoints만 허용한다.

4. **Colab 환경과 제한 시간.** CPU 런타임에서 Python 3.13을 쓴다. 정확한 Python 버전과
   설치 패키지 문자열은 `environment.json`에 기록한다. `requirements-e01.txt`는 준비된
   로컬 환경에서 확인한 버전이다. 새 Linux Colab에서는 설치와 호환을 따로 확인해야 한다.
   torch와 torchvision만 고정한 공개 버전과 같은 `+cpu` 빌드를 허용한다.
   `+cu130` 등 다른 로컬 버전 표기나 Python·패키지 버전 불일치가 있으면 중단한다.

   **제한 시간.** 4시간 타이머는 Drive를 마운트하기 전에 시작한다. 설치와 계산·게시 하위
   프로세스는 남은 시간 안에서 실행한다. 마운트나 첫 tar 로드가 지연되면 다음 셀에서 만료
   여부를 확인하고, 시간이 지났으면 후속 작업을 멈춘다.

   **프로세스 종료.** 감독 프로세스를 `start_new_session`으로 시작해 그룹 리더로 두고,
   명령의 원래 종료 코드는 별도 파이프로 받는다. 명령이 먼저 끝나도 감독을 회수하기 전에
   해당 그룹에 SIGTERM을 보낸다. 남은 예산 안에서 최대 2초 기다린 뒤 SIGKILL을 보내고
   감독을 회수한다. 회수 대기는 최대 2초다. 회수한 그룹 번호에는 다시 신호를 보내지 않으며
   정리가 끝났을 때도 전체 제한 시간을 확인한다.

   **실패 기록.** `logs/<stage>.lifecycle.json`에 원래 종료 코드나 예외, 정리 실패, 시간
   초과를 각각 기록한다. 정리가 실패하면 원래 결과를 기록에 남기고 `StageCleanupError`로
   종료한다. Colab 연결이 끊기면 새 게시 폴더를 검증해 완료 여부를 판단한다. 재실행에는 새 job ID를 쓴다.

5. **게시 전 확인과 출력.** 매개변수를 검사한 뒤 Drive에서 게시 코드를 먼저 시험한다.
   `exports/e01_fsprobe/<job_id>/synthetic/payload.json`에 고정 문구와 job ID만 쓴다.
   시험용 표지의 스키마는 `nova508.e01.fsprobe/v1`이며 `verify_probe`로 검증한다.
   VM의 `fsprobe.json`에는 디렉터리의 장치와 inode, 표지를 기록한다. `logs/fsprobe.log`에는
   결과 또는 실패한 연산명과 errno를 기록한다.

   확인에는 실제 게시와 같은 디렉터리 fd, `O_NOFOLLOW`와 `O_EXCL`, `fsync`, 해시 재읽기,
   파일 목록 검사와 마지막 완료 표지를 쓴다. 확인에 실패하면 변환을 시작하지 않는다.
   변환 시작 직전과 게시 폴더를 만들기 직전에 확인 폴더의 내용과 장치·inode를 다시 대조한다.
   결과가 달라졌거나 4시간 제한을 넘겼으면 중단한다. 확인 폴더는 남겨 두고 같은 job ID로
   다시 쓰지 않는다. 실제 Colab Drive 마운트에서 이 방식의 호환 여부는 별도로 확인해야 한다.

   **출력 파일.** `nova508_work/exports/e01/<job_id>/`의 `<run_id>/` 두 곳에 ONNX,
   4종 TFLite, 파일별 sidecar v2, export manifest, 수치 대조와 val 보고를 쓴다.
   주 INT8 모델은 float I/O를 쓰며 int8io는 보조 산출물이다. `private/`에는 선택표,
   환경, 계산 결과, stdout과 stderr 로그를 두고 모델 배포에서는 제외한다. 이미지와 보정
   npy는 게시하지 않는다. 모델을 전달할 때 CPU·환경 로그, 코드 tar SHA, 모델 식별값 네 개를 함께 둔다.

   **게시 경계와 완료 확인.** 게시 루트 아래의 각 경로 성분을 `O_NOFOLLOW`로 열고 고정한
   디렉터리 fd에서 새 파일만 만든다. 복사, 해시 확인, 완료 표지 작성 직전에 디렉터리의 장치와
   inode가 같은지 확인한다. 바뀌면 중단하고 해당 경로에 다시 쓰지 않는다. 전체
   `SHA256SUMS`를 쓴 뒤 `COMPLETE.json`을 마지막에 만든다. 완료 표지를 여는 순간
   상위 폴더가 교체되면 경계 밖 쓰기는 막히지만 옮겨진 폴더에 빈 표지가 남을 수 있다.
   산출물을 사용하기 전에 `export.e01_publish.verify(Path(<게시 job>), <job_id>)`로
   표지, 파일 목록과 해시를 검증한다. 이 검사는 빈 표지, 부분 표지, 해시 불일치를 거부한다.
   기존 Drive 파일은 삭제하거나 이름을 바꾸지 않는다.

6. **val 제외와 선택.** 표의 image_sha256만 비교해 test 또는 공통 보류와 바이트가 같은 val을 모든 변환 용도에서 제외한다. 제외는 정확히 1장이어야 하며 0장/2장 이상이면 이미지 추출 전에 중단한다. 승인된 E01의 val은 602장에서 601장(s1 182 · s2 191 · s3 228)으로 줄어야 한다. 보고 문구는 "val 602장 중 test 와 바이트가 같은 1장 제외"이며 준비 요약·export manifest·val 보고에 제외 장수와 제외 전후 실제 교집합 수를 기록한다. 교집합은 분할 쌍별 image_key/image_sha256/group_id의 고유값 수이며 제외 장수는 val 행 수다. train↔다른 분할의 바이트 중복과 모든 분할 간 key/group 중복은 중단한다. 같은 분할 내 바이트 중복은 val 전량 확인에 모두 남기고, val 8/50 선택만 SHA별 첫 alias를 남긴 뒤 seed 0으로 뽑는다. 고유 SHA 수가 부족하면 중단하며 제외된 행은 비공개 선택표·이미지 추출·대조·폰 후보에 넣지 않는다. 체크포인트와 비교하는 원천 데이터 식별자는 학습 때의 원래 인덱스로 보존한다.

7. **출력 검사와 INT8 판정.** 학습 코드의 무증강 cv2 입력, 후처리와 채점기를 네 실행기가
   공유한다. `tolerances_v0`의 잠정 허용오차를 적용하고 INT8 기록 전용 분기에서도
   출력 모양과 유한값을 확인한다.

   **2 pt 경계.** val 3사일로의 mAP50 단순 평균에서 INT8이 2 pt를 초과해 떨어지면 FP16을
   배포 판으로 지정한다. 기록한 십진 점수를 정확한 유리수로 바꿔
   `100×(합_PT−합_INT8)≤6`으로 판정한다. epsilon은 쓰지 않는다.
   `int8_drop_pt_exact`의 분자와 분모를 정확값으로 기록하고 `int8_drop_pt`는 표시용으로 쓴다.
   표시용 값이 2로 반올림돼 경계의 어느 쪽인지 가려질 때에만 해당 방향의 인접 float를
   표시한다. 판정은 여전히 정확값에 따른다. FP32와 FP16에 별도 성능 합격선은 없으며
   mAP50가 정의되지 않으면 합격으로 처리하지 않는다.

   **중단 조건.** 원파일, state, config, 분할, 승인, 코드, 전체 val 포함 여부가 맞지
   않거나 출력 모양 또는 유한값 검사에 실패하면 중단한다. 불완전하거나
   손상된 결과 JSON, 명령 실패, 시간 만료가 발생하면 다음 단계로 넘어가지 않는다.
   VM에 중단 로그를 남기고 기존 Drive 파일은 덮어쓰거나 지우거나 이름을 바꾸지 않는다.

폰 기준 검출은 [E01 폰 기준 자료](README-e01-phone-ref.md)에서 다룬다. 폰 사진 반입에는 별도 승인이 필요하다.
