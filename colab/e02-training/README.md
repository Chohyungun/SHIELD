# E02 임시 검출 모델 학습

640 px 노트북에서 설정 셀을 먼저 실행했습니다. 같은 런타임에 모델과 입력 설정별로 재학습 셀을 추가해 가상 사일로 학습을 비교할 자료를 만들었습니다.

| 셀 또는 노트북 | 실행일 | 연결된 코드 커밋 | 원본 셀 SHA-256 |
|---|---|---|---|
| [fedavg-11s-640-parameters-01.py](./fedavg-11s-640-parameters-01.py) | 2026-11-30 | `bbdff9638a4b1305bb623ce170de5fc3a2d855c8` | `f0f3fa0c45e1c3920b50895580210cd47e013f31cc6f690d5c7864dffdc93932` |
| [fedavg-11s-640.ipynb](./fedavg-11s-640.ipynb) | 2026-11-29/30 | `bbdff9638a4b1305bb623ce170de5fc3a2d855c8` | `ca5f23619c48d4a62877c7b2c396ad30b77adb41672dabffa1eee9ae9be9f2e8` |
| [pooled-11s-640-parameters-01.py](./pooled-11s-640-parameters-01.py) | 2026-11-30 | `67f8e12061cc8185dc7c6dbc63c37d096308b16d` | `270996b6ef2ca7f4e73a4905421f4237d22e9a6b7ace65e6b0d91217fd6c754d` |
| [pooled-11s-640.ipynb](./pooled-11s-640.ipynb) | 2026-11-29/30 | `67f8e12061cc8185dc7c6dbc63c37d096308b16d` | `3c7deaf0e0f6b2f57fd4196619839025f0ece58a15fa4c748474e913c5170b04` |
| [run_fed_g.py](./run_fed_g.py) | 2026-11-29/30 | `e935789f62fbf837848fb5133e31be2bb6fa8185` | `2b802361112143f2067491042c3e84b88c42703e8d6d245aa444edd9454fd63e` |
| [run_fed_gbox10.py](./run_fed_gbox10.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `35de500ad8d456fc5bdf0148d555c4c0c5bcb163b461067118cf3e8171fa3840` |
| [run_fed_goff60.py](./run_fed_goff60.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `740a22f924ca78026196b59b08b0949a7bea8a1096ec2c16fd961845783d084c` |
| [run_fed_gseed1.py](./run_fed_gseed1.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `6e4ba33acf5fb5d87ea85ebc0409d77f4cb0db9dccdfde717e6b9127ff251ae1` |
| [run_fed_gseed2.py](./run_fed_gseed2.py) | 2026-11-29/30 | `1f4d5ffc92ac909b8019fef69a1511820c050baa` | `712336a46345aebbacdbb26a9e7f034f3f3671a57127acbdeee3f9def5db989e` |
| [run_fed_k_revised.py](./run_fed_k_revised.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `a959fd4eb848f9f87239a0125e293d0070719856a941cb61a23bc7157ba16dfb` |
| [run_g.py](./run_g.py) | 2026-11-29/30 | `b62de00c148f7fbb17e46587382a51200e08aa34` | `f62e142089ca5b33892546a7ac7a8caf63b47fdeb9d9f3266f7e1a9e9525d8bd` |
| [run_k.py](./run_k.py) | 2026-11-29/30 | `b62de00c148f7fbb17e46587382a51200e08aa34` | `07d9e6face730f57bfc7cb2a966b80ab39dda52f02d645f9373f08efa22e4943` |
| [run_m.py](./run_m.py) | 2026-11-29/30 | `b62de00c148f7fbb17e46587382a51200e08aa34` | `d6bcab941c1fe36d1205e5f9962fbf693835a8bce230649f063e6f5675eefdd0` |
| [run_n.py](./run_n.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `1a8d81b2c2d5bc1936057180a6e8359dd6eac57b297b3fa5ae82dc75d28d14d0` |
| [run_p_revised.py](./run_p_revised.py) | 2026-11-29/30 | `8562f931c515e65dc70cee00ea7b7d564952e4c2` | `871437ecfe9dabdd174bd82a4d2e693c8dadf7155b2857bb5b3e46b8e5699d9e` |
| [run_scale075.py](./run_scale075.py) | 2026-11-29/30 | `7efad2b67cefe96087b3a205d844acfeaee51f7e` | `1051c9cb1dca0eacaec67fff71b2d4750c4a221ff58285906ab580e011c66a35` |
| [train-11s-1280-01.py](./train-11s-1280-01.py) | 2026-11-30 | 셀 본문에 별도 표기 없음 | `0020ac1ce0d299f1b7752d9df71a849b85e8bbc3e7dfa73844aa22cd1e0d5549` |
| [train-11s-1280-02.py](./train-11s-1280-02.py) | 2026-11-30 | `184a770262bed210538f5cc212dbd97f78aabd46` | `d4c6e952a8891f7ad950785e2279eb2bc1161790f916dde135ea231e006bf23b` |
| [train-11s-960-01.py](./train-11s-960-01.py) | 2026-11-30 | `184a770262bed210538f5cc212dbd97f78aabd46` | `c1d5c87ae9eeda2c89261aa684816364518499b5ded46da0f994d3849ae142d5` |
