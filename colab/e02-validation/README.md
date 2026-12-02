# E02 검증셋 진단과 집계

학습이 끝난 뒤 검증 결과를 요약하고 운영점을 탐색했으며 후처리도 진단했습니다. 같은 실험 태그를 가진 학습 셀과 짝을 이룹니다.

[`late_raw_fed_g.py`](late_raw_fed_g.py)는 기존 FedAvg 결과로 검증 진단을 다시 실행합니다. `N24a snapshot SHA-256 differs`가 나오면 작업 폴더의 `code/<CODE_COMMIT>.tar`가 셀의 `CODE_SHA256`과 같은지 확인합니다.

| 셀 또는 노트북 | 실행일 | 연결된 코드 커밋 | 원본 셀 SHA-256 |
|---|---|---|---|
| [audit-validation.py](./audit-validation.py) | 2026-11-29/30 | `8bc8dad4bcbde228b34db48e9c8967c682e9736c` | `19f35d2c1399164113f7d5dd299524149f70313350f1d7e5f5e68c9f4800c8e0` |
| [diagnostic-scoring-fedavg-01.py](./diagnostic-scoring-fedavg-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `d33253a86b480aa491b1eb3374c06bbe5811b01103de37b1eb0f00e7ab4bd7b1` |
| [diagnostic-scoring-pooled-01.py](./diagnostic-scoring-pooled-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `9529a9ff97192291bc9c454d20289976bce61d633a58dde845bcf5fb5c14f191` |
| [experiment-overview-01.py](./experiment-overview-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `8979c602da2676f54175c132bfdbf1d9441497586df9fba2b6397418e14e4524` |
| [input960_fed_g.py](./input960_fed_g.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `dac9b14ebce0ed9ecb72720f3ca18a2b1332560793904c407c8ebd85fe794ea8` |
| [late_raw_fed_g.py](./late_raw_fed_g.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `1694068df748a6a7e68cd3f09e862f88156851cf88c4fd0f1024a95ab22bf16b` |
| [miss_c.py](./miss_c.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `2f80fb230a592370a3e08faf3a42e765b4c08e29fc00f68117862036b18108f2` |
| [miss_fed_g.py](./miss_fed_g.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `97ae7c48671241facf3d9b7c37b9078daffc1d6e5fc695ae46d3d922df586717` |
| [miss_fed_k.py](./miss_fed_k.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `24dba17d4c51fb79ef7efb95979be9b091b4398ac638e269690ea05e534fa475` |
| [miss_g.py](./miss_g.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `1a121f127e5f4c5e13d9df58c790a5863e7f1351cbc92bd92255955a0ca682d2` |
| [miss_k.py](./miss_k.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `6537cfcbb848958f480f4871a4057af2e7d2f62210fedccf3fab0f72600efb8c` |
| [miss_m.py](./miss_m.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `0be2fdb2fe5fb7beea16ce2c71d0a8c559d8b632be1c2b932e23304640a6b55b` |
| [miss_n.py](./miss_n.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `9987a31f96bf60c2d4ac13a9ec8c72f0d1be15a50f98235c229b0b38218cf677` |
| [miss_p.py](./miss_p.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `48387b853724935cc0f63e5f2dca3d4a4e5b554b7ca0f17d2f5af8c86a8631d3` |
| [miss_scale075.py](./miss_scale075.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `60d7f594a64bdb3d126d11a46d9985c94243bcb6267a032bdb68346f457b35f4` |
| [nms_fed_g.py](./nms_fed_g.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `5d7d576f20ad97ad8c7099a08ea46e75d04538acbe6e26d1fbb53ad1a5cd6818` |
| [nms_g.py](./nms_g.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `c270175d4a243854719e2db6897a65f092aae3f1fbbc469c8d50b03f769abc38` |
| [nms_k.py](./nms_k.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `aac8ca4738a583c57bfa45f83ef14fdafe35b3bd11db234c459ec1a389fd127b` |
| [nms_low_fed_g.py](./nms_low_fed_g.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `26dd2f6c6f2be0d00adf9070270b33ec3c135cf91f6d37c5b16dfcae91effe37` |
| [nms_low_g.py](./nms_low_g.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `5e673865b03928c002d1913d3bac9ff6ec16cac5eda1de8e7cbd35187cb849e8` |
| [nms_low_k.py](./nms_low_k.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `5a6a7b0ebf26b27c77340121ead95cd607442aec5460190f7d708d6fb8a923ff` |
| [rel_c.py](./rel_c.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `9ec1e6b7c6a5a653cfb034f5a888c09f633a8f2135616502448966ecb1dedaab` |
| [rel_fed_g.py](./rel_fed_g.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `bbfe94a56da7c459d3a3638024d76ed26f709e1739277ed90b1e7ef6543cbb01` |
| [rel_g.py](./rel_g.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `8d63f2c84eabfefb83f229e0465f68b3fc8b9320943c9ca084a16b8c6c167860` |
| [rel_k.py](./rel_k.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `b44d3a110a8a540054649a2e3aabb02d104e7cd36c36ae5a2cf07ae1d25db479` |
| [rel_m.py](./rel_m.py) | 2026-11-29/30 | `7310b4c4973fd5f85ea2a866718193edd7a04887` | `d95fc3d8f6cee3868610276b25926619bc89b4bf925a68c16e6a8a8af9d68477` |
| [sum_c.py](./sum_c.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `c2ce21b5a3aba11bab36662478a20c8d162faefd47e943e3a05a74faeaf113bb` |
| [sum_fed_g.py](./sum_fed_g.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `c7c733c0fd0f35d2e270dd33549cebcbe1d737348d5278fa441eafc7ecc5fd94` |
| [sum_fed_k_v2.py](./sum_fed_k_v2.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `50b38d69eb9cdb643b960213ed5cceb5b0f222e1f7fb742d411cc824f0bf2986` |
| [sum_g.py](./sum_g.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `49d7c433ffcad50b1ce85dcc45a173762ee21cd9fd5bb26722c60a4989cda99a` |
| [sum_k.py](./sum_k.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `ec7f31c752019510349dba69d9463be7e9124f84767606ba67fcb97d3e9d280a` |
| [sum_m.py](./sum_m.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `a10ac0b3c9be255d284ffee0eec943333313aef90eab1fa711b3c5cf1378d9f5` |
| [sum_n.py](./sum_n.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `ea63d0d0a0155746c5d5c79e5ca58ec0a7646cd882c920153365691546c2ecf1` |
| [sum_p_v2.py](./sum_p_v2.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `85b043ee4374806a4013de83584affad8bdcd3ac1b844aa36280fbb51f9c1ac7` |
| [sum_scale075.py](./sum_scale075.py) | 2026-11-29/30 | 셀 본문에 별도 표기 없음 | `ff55409ffc55487e50adcb00e01f1215e4d963ff16fe95368767d72096ca124d` |
| [sweep_c.py](./sweep_c.py) | 2026-11-29/30 | `a30cc8bcf8c853bce79c1a27e1c254f2b6203eab` | `f1d135bf97ad2ccc808431e8737ebac5dd13642a2fce6fa283f4af636d6aa03a` |
| [sweep_fed_g.py](./sweep_fed_g.py) | 2026-11-29/30 | `a30cc8bcf8c853bce79c1a27e1c254f2b6203eab` | `19c67c1995e33ed7e795337877b1b22242187ad7611579e1936cd8530ac536a5` |
| [sweep_fed_gbox10.py](./sweep_fed_gbox10.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `fa73cc7569fa34505f37e5fdd4de6c9a891c63ee091a7c66404ee9335e3ad01e` |
| [sweep_fed_goff60.py](./sweep_fed_goff60.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `e97971d135dee20ea984733a42bb73c7e60078e5c32cc7f0a4dc0a2d394c721a` |
| [sweep_fed_gseed1.py](./sweep_fed_gseed1.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `4af1b912a48380887dd064fa46ab1bf458541060568c2201c1c2c64b2109bf4f` |
| [sweep_fed_gseed2.py](./sweep_fed_gseed2.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `43441832b5930f796d999284fc6363be8ff8ecdad65e1a2109e48f2787fab7fc` |
| [sweep_fed_k_revised.py](./sweep_fed_k_revised.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `b41908f62f8fa7027d4ee8e63ca9616781313e7955e7e540ec7b7293a560d2d2` |
| [sweep_g.py](./sweep_g.py) | 2026-11-29/30 | `a30cc8bcf8c853bce79c1a27e1c254f2b6203eab` | `6837e53b708497796988b874a1486c4c7fe511e2e0a9781c654c125a156bfc45` |
| [sweep_k.py](./sweep_k.py) | 2026-11-29/30 | `a30cc8bcf8c853bce79c1a27e1c254f2b6203eab` | `3a42c0d05f251ca97a1f96f1b012e23fc6bb7e90fff48361787ea7ca9a45d1ea` |
| [sweep_m.py](./sweep_m.py) | 2026-11-29/30 | `a30cc8bcf8c853bce79c1a27e1c254f2b6203eab` | `181656f294439f02e3cdf3c0dd83a54450a7b5a51e968d06dfcc718572fb1ab9` |
| [sweep_n.py](./sweep_n.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `88198d39f3213247fe61855eae2ac970a06def26fbd372122627679ed8026c52` |
| [sweep_p_revised.py](./sweep_p_revised.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `813a067c6e68ec1eb618abb4aead8639dbf52e2a189cca50db12b61f7cb35d85` |
| [sweep_scale075.py](./sweep_scale075.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `b651ea8166523ce7ef66929b9cf2489cddc4393bde2e96427c81120fa93e99d5` |
