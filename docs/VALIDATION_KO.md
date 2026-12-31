# LICA 검증 예제와 적용 범위

모든 기능은 같은 저장소에서 사용할 수 있다. **적용 사례**는 실제 연구 형상과 운전 조건을 계산해 본 이력이다. **기준 비교**는 해석해, 독립 계산 또는 문헌 기준값과 비교한 범위다. **기능 예제**는 보존, 부호, 대칭, 재시작, 제한된 연성 등을 확인한 단계다. 비교 범위가 다르면 같은 모듈이 여러 표에 등장한다.

현재 공개 자료는 실험으로 장비 성능을 검증했다는 근거를 제공하지 않는다. 코드가 실행되거나 회귀 검사를 통과했다는 이유만으로 적용 사례로 분류하지 않는다. 증거가 없는 조합은 미확인으로 기록한다.

## 형상과 운전 조건을 다룬 적용 사례

| 기능과 코드 | 확인할 예제와 결과 | 다른 작업에서 확인할 사항 |
|---|---|---|
| 물–고체–물 CHT · gyroid_cut_cht gyroid_ibm gyroid_steady gyroid_native | [자이로이드 열교환기](GYROID_METHOD_ANALYSIS.md) · [완료 기록](../results/review.json) · [계산별 근거](../evidence/completed_campaign/cases) | 같은 유량과 입구 온도에서 비교했다. n48→72의 압손 변화가 열량 변화보다 컸다. 새 피치, 벽 두께, 유량에서는 유로 연결성, 면적, 압손과 열수지를 다시 확인한다. |
| 냉각판·열교환기와 시스템 연결 · cartesian_plate component_geometry cpu_stack cooling_loop cpu_system_analysis mixed_outlet | [단품 계산](../tools/run_cpu_loop_component.py) · [고체 층 검사](../tools/check_cpu_stack.py) · [시스템 검사](../tools/check_cpu_system_analysis.py) | 연구 적용 이력과 공개 가능한 검사 자료의 범위가 다르다. 시스템 검사는 합성 입력을 사용한다. 고체 층 검사는 별도 유동 파일이 필요하다. 새 부하의 칩 온도와 재유입량은 개별 CFD 수렴 후 확인한다. |
| 회전 브레이크 과도 CHT · gyroid_native pressure_direct native_advection | [브레이크 사례](BRAKE_TRANSIENT.md) · [공개 검사](../evidence/brake_transient_checks.json) | 원 작성자의 기록은 짧은 과도 응답과 재시작 비교까지다. 정상 냉각 성능, 전체 운전 시간 및 격자 독립성은 별도 확인한다. |

## 기준값과 비교하는 검증 예제가 있는 범위

| 기능과 코드 | 비교 기준과 예제 | 아직 별도로 확인할 사항 |
|---|---|---|
| 입구 벽 온도 분포와 첫 구간 길이 · water_crossramp water_crossbound water_crossmarch | [구간 적분과 환상 유로 검증](WATER_CROSSRAMP.md) · [독립 반경 계산과 48개 비교](../evidence/water_crossramp.json) | 고정 밀도와 질량유량에서 벽 온도 분포와 첫 구간 길이의 영향을 분리했다. 입구 온도 이탈이 줄어도 출구 온도와 압손 오차는 남는다. 같은 축 분할의 수치 기준과 비교한 결과로, 다중 재료 접촉과 3차원 압력 보정은 별도 검증이 필요하다. |
| 가열 입구의 온도 범위와 공유 면 열량 · water_crossbound water_crossmarch | [전도 행렬의 벽 온도 응답과 국소 저항 적용](WATER_CROSSBOUND.md) · [기존 거절 사례 재검사와 반경 기준](../evidence/water_crossbound.json) | 체적 열원이 없는 후방 차분에서 온도 범위를 벗어나면 해당 삼각형과 주변의 전도 저항을 바꿔 다시 푼다. 비직교 단면에서 열량 정확도를 보장하지 않는다. 온도 의존 열전도율, 다중 재료와 3차원 운동량은 별도 검증 대상이다. |
| 환상 유로의 누적 압손과 열량 · water_crossmarch water_crossmu | [여러 구간의 유량과 엔탈피 전달](WATER_CROSSMARCH.md) · [축방향 분할, 반경 기준과 입구 온도 이탈](../evidence/water_crossmarch.json) | 고정 질량유량에서 국소 압력구배를 적분하고 양 벽 열량을 검산한다. 온도 범위를 벗어난 해는 거절한다. 단면 형상이 일정한 층류 모델로 한정하며 3차원 압력 보정과 실제 열교환기의 압손 검증은 남아 있다. |
| 계산 온도와 국소 점도의 되먹임 · water_crossmu water_crossheat | [고정 질량유량에서 환상 유로 한 구간](WATER_CROSSMU.md) · [점도 고정 대조군과 독립 반경 계산](../evidence/water_crossmu.json) | 삼각형 온도를 축방향 운동량에 반영하고 횡방향 면 유량과 열량을 반복 갱신한다. 단면 해를 같은 축방향 이산화에서 비교했다. 다구간 비교는 위의 별도 예제를 참조한다. 횡방향 운동량과 가변 밀도는 미검증이다. |
| 횡방향 이류와 전도 · water_crossheat water_crossflux water_annular_mu | [환상 유로의 온도 제조해와 벽 열량](WATER_CROSSHEAT.md) · [삼각형 열수지와 오차](../evidence/water_crossheat.json) | 고정 밀도·비열·열전도율에서 축방향 유속과 복원 유량에 따라 온도를 전진시킨다. 주어진 온도장의 점도만 운동량에 반영한다. 계산한 온도와의 연성은 위의 별도 예제를 참조한다. |
| 국소 점도와 횡방향 유량 재분배 · water_crossflux water_annular_mu water_annulus | [원형 환상 유로 반경 적분과 절단면 유량](WATER_CROSSFLUX.md) · [격자·보존·스칼라 및 거절 사례](../evidence/water_crossflux.json) | 주어진 벽 온도에서 축방향 유속 분포를 구하고 연속식으로 횡방향 면 유량을 복원했다. 고정 밀도에서 수동 스칼라의 이류만 확인했다. 횡방향 운동량과 압력 보정, 에너지 되먹임은 별도로 검증해야 한다. |
| 병류 환상 유로의 축방향 온도 발달 · water_axwall water_cylwall water_annulus | [단열 외벽과 유량·압손 되먹임](WATER_AXWALL.md) · [반경 기준해와 격자별 실패 사례](../evidence/water_axwall.json) | 고정 밀도에서 양쪽 유체의 엔탈피 변화와 고체벽 전달 열량을 비교했다. 각 단면의 혼합평균 온도로 점도를 평가한다. 단면 내 점도 변화와 횡방향 유동, 3차원 압력 보정은 범위 밖이다. 입구가 미분해되면 절점 온도 범위를 벗어날 수 있다. |
| 원통 고체벽과 두 물 유로 · water_cylwall water_annular_mu water_annulus | [직렬 열저항과 두 유로의 압손 기준해](WATER_CYLWALL.md) · [격자·계면 열유속·실패 사례](../evidence/water_cylwall.json) | 양쪽 계면 온도를 함께 구하고 온도별 점도를 적용했다. 질량유량과 밀도는 고정이다. 국소 열유속은 평균보다 오차가 크다. 축방향 온도 발달과 유동에서 온도로 돌아오는 되먹임은 별도 과제다. |
| 두 벽 온도와 국소 점도 · water_annular_mu water_annulus water_cht | [환상 유로의 로그 온도 해와 전단 적분](WATER_ANNULAR_MU.md) · [격자·위치별 비교](../evidence/water_annular_mu.json) | 축방향으로 일정한 두 벽 온도에서 압손과 전단 분배를 비교했다. 밀도와 열전도율은 고정이다. 축방향 온도 발달, 고체벽 및 반대편 유로와의 연성은 다루지 않았다. |
| 희석 종수송 · species | [가우스 펄스의 이류·확산 해석해](../tools/species_checks/test_species.py) | 실제 챔버 퍼지의 체류시간, 다성분 확산 및 반응 |
| 습윤면 · wet_surface | [환상 유로](../tools/species_checks/wet_annulus.py) · [전도와 습윤 외벽](../tools/species_checks/coupled_tube.py) | 이동하는 팬에서의 응축수 분포와 배출 |
| 계면 수송 · vof gyroid_vof | [절단 평면의 기하학적 체적](../tools/vof_checks/test_plic.py) · [역전 유동 복귀 오차](../tools/vof_checks/return_flow.py) | 실제 유로의 절단 셀, 누적 계면 변형과 작은 방울 보존 |
| 자유표면과 젖음 · vof_flow vof_momentum vof_surface vof_wetting | [투영 행렬 비교](../tools/vof_checks/test_vof_flow.py) · [액적 Laplace 압력](../tools/vof_checks/two_phase.py) · [접촉각](../tools/vof_checks/test_wetting.py) | 정적 각도 기준이다. 액막 파단과 분열·합체는 추가 검증이 필요하다. |
| 꼭짓점 부근의 절단 체적과 PLIC 역산 · vof_vertex vof vof_wetting | [모서리 비율과 국소 좌표 확대](VERTEX_CUT.md) · [기본·국소·반올림 처리 비교](../evidence/vertex_cut.json) | 선택 경로에서 단일 꼭짓점과 양쪽 미소 변위를 비교했다. 원래 입력은 국소 좌표에서 역산해도 벽 삼각형 생성이 중단된다. 반올림 모드에서는 노드 하나를 0으로 바꾼다. |
| 동심 환상 유로의 절단 단면 · water_annulus water_bore component_geometry | [압력·벽 전단·열전달 기준해](WATER_ANNULUS.md) · [격자·간극·중심 이동·미세 절단 기록](../evidence/water_annulus.json) | 일정 물성, 완전 발달 층류, 한쪽 벽만 가열 또는 냉각한다. 동일한 직선 절단면의 1차·2차 요소를 비교했다. 국소 열유속 오차는 평균보다 크며, 원통벽 전도와 두 유로의 연성은 별도 검증이 필요하다. |
| 두 원관의 압력차와 대향류 열교환 · water_counterflow water_massline transient_mass | [일정 물성 ε–NTU와 독립 경계값 문제](WATER_COUNTERFLOW.md) · [양쪽 유량과 열량, 격자별 오차](../evidence/water_counterflow.json) | 양쪽 압력차를 지정한 정상 1차원 층류다. UA를 높일 때 유량 고정과 압력차 고정에서 열량 변화 방향이 달랐다. UA는 입력값이며 벽면 열전달과 3차원 형상의 예측은 검증 범위 밖이다. |
| 압력차로 결정되는 물의 질량유량 · water_operating water_massline | [가열·냉각 적분해와 두 정상해](WATER_OPERATING.md) · [압력별 격자 오차와 거절 기록](../evidence/water_operating.json) | 일정 열량을 가한 단면 평균 원관이다. 성긴 격자에서 해가 사라지거나 생겼다. 정상해의 동적 안정성과 실제 3차원 유로의 검증은 남아 있다. |
| 가열·냉각 관의 질량 보존 · water_massline transient_mass water_cht | [축방향 압력 보정과 독립 온도 적분](WATER_MASSLINE.md) · [두 유량 조건과 밀도 비교](../evidence/water_massline.json) | 열량을 지정한 단면 평균 1차원 층류다. 온도에 따라 밀도와 점도가 변한다. 3차원 절단 셀과 비정상 밀도 저장항은 별도 검증이 필요하다. |
| 원관 점성 소산과 온도 의존 점도 · water_dissipation water_radial water_bore | [압력 일과 발열, 반경 적분 기준해](WATER_DISSIPATION.md) · [격자와 온도별 검산](../evidence/water_dissipation.json) | 축방향 온도 변화가 없는 단일 유로다. 고정 밀도·열전도율과 지정 질량유량에서 국소 점도를 갱신한다. 체적 열원과 점성 발열을 구분했다. |
| 원관의 반경 방향 전도와 열전달 · water_radial gyroid_cut_cht water_bore | [절단면 열유속과 완전 발달 Nu 기준해](WATER_RADIAL.md) · [격자별 수치와 역방향 열유속 기록](../evidence/water_radial.json) | 한 단면에서 일정 물성 전도와 층류 엔탈피 감소를 분리해 검증했다. 이차 재구성은 선택 기능이다. 입구 발달, 얇은 격벽과 실제 3차원 열교환기 적용은 추가 검증이 필요하다. |
| 원형 관 절단셀의 압력·벽 전단 · water_bore component_geometry | [세 격자와 중심 이동, 반지름 변화](WATER_BORE.md) · [수치표와 미세 절단 실패](../evidence/water_bore.json) | 원관의 완전 발달 층류와 반지름 방향 점도 분포를 독립 적분해 비교했다. 3차원 압력 보정과 벽면 열유속은 검증 범위 밖이다. |
| 정사각 관 절단셀의 압력과 벽 전단 · water_aperture gyroid_ibm | [격자 위치 5종과 점도 구배](WATER_APERTURE.md) · [수치표와 압력 실패 기록](../evidence/water_aperture.json) | 실제 벽에서 속도가 0인 보간과 완전 발달 단면 압력 가정을 적용했다. 각 셀의 질량을 검사했다. 곡면·횡류에는 적용할 수 없다. |
| 물의 직선 유로 압력 보정 · water_duct gyroid_ibm vof_flow | [정사각 관 급수와 온도별 점도 사인 전개](WATER_DUCT.md) · [격자·벽 전단·압력 수치표](../evidence/water_duct.json) | 완전 발달 직선 유로의 고정 밀도 Stokes 해를 검증했다. 압력구배와 네 벽면의 적분 전단을 대조했다. 부분 개구면과 입구 발달은 범위 밖이다. |
| 층류 점성 응력 · water_shear vof_flow | [평판 압력 구동 적분해와 3차원 제조해](WATER_SHEAR.md) · [오차와 반복 기록](../evidence/water_shear.json) | 물의 점도 구배와 4배 점도 단차에서 속도·유량·전단을 대조했다. 3차원은 절단면 없는 직교격자의 대칭 응력 연산만 확인했다. |
| 물의 온도별 물성과 엔탈피 수송 · water_cht gyroid_cut_cht | [물성표 중간점과 독립 열수지 비교](WATER_ENERGY.md) · [수치와 거절 기록](../evidence/water_energy.json) | 0.2 MPa 절대압의 단상 물 5~100°C다. 주어진 면 질량유량에 비열 적분과 열전도율을 적용한다. 이 유량 지정 경로에서 밀도와 점도는 조회만 한다. |
| 구면 벽의 전단과 접촉선 이동 분리 · vof_depth vof_paired vof_footprint | [반경에 따라 회전량이 다른 액적](WALL_SHEAR.md) · [회전과 고정 접촉선의 비교 18건](../evidence/wall_shear.json) | 32격자 고정 접촉선에서 평균 허위 속도가 4.839에서 0.045 mm/s로 줄었다. 큰 변위 3건은 표본 부족과 조건수로 중단했다. 단일 고정벽과 두께 방향 선형 변화 가정에 한정한다. |
| 구면 벽 접촉선의 행 전환 · vof_paired vof_footprint | [회전하는 구형 액적의 속도 기준](CURVED_CONTACT.md) · [방향과 벽 위치 비교 24건](../evidence/curved_contact.json) | 32격자 0.1셀에서 평균 오차가 7.62%에서 0.82%로 감소했다. 10건은 오차가 커졌고 48격자 0.6셀은 양쪽 표본이 부족해 중단됐다. 90° 고정벽의 강체에 가까운 이동에 한정한다. |
| 구형 액적의 초기 체적과 미세 변위 · vof_ball vof_footprint | [구의 경계 적분과 독립 단면 적분](CONTACT_STEP.md) · [격자와 벽 위치에 따른 오차](../evidence/contact_step.json) | 작은 변위의 평면 오류는 줄었으나 구면 32격자에서 0.1셀 회전 시 평균 오차 7.62%가 남았다. 격자 꼭짓점과 거의 일치한 경사면 한 건은 PLIC 격자 검사에서 중단됐다. |
| 접촉선 변위와 전단 편향 · vof_footprint vof_dynamic | [두 시각의 PLIC 교선 및 벽면 외삽](FOOTPRINT.md) · [속도 오차](../evidence/footprint.json) | 평면 병진과 구면 회전의 지정 운동을 비교했다. 0.005격자 이동에서 평균 오차가 기준 속도의 24.93%까지 커졌다. 두 층 보정은 90° 평면 전단에 한정한다. |
| 접촉선의 상대 속도와 동적 접촉각 · vof_dynamic vof_wetting | [경사 평면과 구면 위 접촉선의 이동 방향](DYNAMIC_WETTING.md) · [부호와 각도 오차](../evidence/dynamic_wetting.json) | 속도를 지정한 기하학적 비교다. 격자에 따라 오차가 단조롭게 감소하지 않았고 실제 액체의 속도·각도 관계는 미검증이다. |
| 정지에 가까운 유동의 압력 투영 · vof_flow moving_mass | [압력 구배와 순환 유량의 이산 기준해](PRESSURE_REFINEMENT.md) · [두 압력 크기와 세 순환 조건](../evidence/pressure_refinement.json) | 선택한 경우 두 번째 보정부터 연립방정식의 크기를 조정한다. 첫 풀이부터 우변이 매우 작거나 유체 영역이 여러 개로 나뉜 경우는 추가 확인이 필요하다. |
| 확산 지배 상변화 · phase_change | [구형 액적 반경 변화와 Maxwell 근사](../tools/species_checks/wet_drop.py) | 이 시험의 구형 계면 가정은 아래 회전·증발 연성 경로에 그대로 적용되지 않는다. |
| 열부력 · thermal_cavity | [정사각 공동의 전도 한계와 Ra=1000의 평균 Nu](../tools/vof_checks/cavity.py) | 내부 장애물과 고 Rayleigh 수에서 열경계층 격자와 물성 범위 |
| 비뉴턴 점성 · rheology | [완전 발달 Carreau 채널의 속도 분포와 독립 적분](../tools/vof_checks/rheology_channel.py) | 회전체 토크, 항복응력과 실제 용액의 전단 물성 |
| 입자와 음향의 개별 연산 · particles fwh | [Stokes 항력 한계](../tools/vof_checks/test_expansion.py) · [조화파와 표면 신호](../tools/vof_checks/acoustics.py) | 실제 입자 부착률, 오염 성장 및 팬의 음압 스펙트럼 |
| 1D 층류 화염 · reacting_column laminar_reference | [Cantera 기준 화염과 분할 적분](../tools/laminar/test_flame.py) · [수치 기록](../evidence/extension_checks.json) | 동일 화학 라이브러리를 공유한다. Le=1 기둥의 짧은 적분을 확인했고 3D 화염과 난류 연소는 다루지 않았다. |
| 액상 농도와 용매 활성도 · coating vof_phase phase_balance | [원관 확산의 해석해와 이상용액 평형](../tools/vof_checks/coating_reference.py) · [오차 기록](../evidence/coating_reference.json) | 고정 단면의 정지 액체와 한 단계 상변화에 한정된다. 실제 코팅액의 증기압과 회전막 두께는 별도 검증한다. |
| 온도 구배에 의한 계면력 · marangoni | [평면과 구의 해석해](../tools/vof_checks/marangoni_reference.py) · [격자별 힘 잔차](../evidence/marangoni_reference.json) | 지정된 온도장에 대한 힘만 비교했다. 구의 순힘 잔차는 비단조적이며 24³에서 곡률 해상도가 부족했다. 액적 이동 속도는 별도 검증한다. |
| 연속 액막의 높이와 곡률 · vof_film | [굴곡진 바닥과 코사인 자유표면](../tools/vof_checks/film_reference.py) · [수평 격자별 오차](../evidence/film_reference.json) | 바닥 전체가 젖어 있는 단일 계면으로 한정한다. 높이와 곡률의 비교이며 두께 방향 유동과 열전달 수렴성은 별도 확인한다. |
| 평탄 액막의 두께 방향 용질 확산 · coating vof_film | [무유속 코사인 해와 셀 평균](FILM_DIFFUSION.md) · [절단 위치 및 시간 간격](../evidence/film_diffusion.json) | 고정된 평탄 액막에서만 비교했다. 한 층에서는 구배를 관측할 수 없고 두 층이 95 대 5로 나뉜 조건에서 선택 모델의 오차가 증가했다. |
| 평탄 액막과 기체의 직렬 열저항 · film_heat vof_phase vof_film | [정상 열유속과 과도 온도 해석해](FILM_THERMAL.md) · [격자와 시간 간격 비교](../evidence/film_thermal.json) | 고정 계면에서 열전도만 검증했다. 연속 열유속을 가정한 계면 온도는 진단용이다. |
| 평탄 계면의 잠열과 평형 온도 · film_heat vof_phase | [양측 열유속이 다른 선형 온도장과 습도 고정 해](FILM_JUMP.md) · [기준값과 오차](../evidence/film_jump.json) | 고정된 평면에서의 열수지와 증기 평형식 비교다. 실제 증발속도, 이동하는 곡면, 액적 접촉선은 추가 검증이 필요하다. |
| 평탄 액막 위 기상 확산 · film_vapor vof_phase | [고정 기체층의 선형 정상해와 과도 확산 급수해](FILM_VAPOR.md) · [두 시간 기준과 격자 비교](../evidence/film_vapor.json) | 유동이 없는 평면 확산에 한정한다. 100 ns에서 두께 64.001격자도 누적 수송량을 약 7.48% 작게 계산한다. |
| 평면 액막의 측벽 응력과 체적 팽창 · vof_film vof_flow vof_phase | [이산 점성 감쇠 모드와 연속식 적분](FILM_PLANARITY.md) · [양측 경계와 팽창·수축 비교](../evidence/film_planarity.json) | 직교격자 점성 연산과 균일 상변화에 따른 기체 유량을 검증했다. 곡면의 벽 전단과 장시간 자유표면 변화는 추가 검증이 필요하다. |
| 수치해법 · pressure_direct steady_globalized | [기준 직접해와 비교](../tools/test_parallel_direct.py) · [잔차 및 압력 투영](../tools/check_globalized_solver.py) · [CPU 할당 기록](NATIVE_PARALLEL.md) | 선택적 백엔드 설치 여부와 실제 스레드 수, 새 형상의 압력 구속식과 조건수를 확인한다. |

## 기능 예제 위주이며 적용 조건의 독립 검증이 남은 범위

| 기능과 코드 | 현재 예제 | 다른 작업에서 특히 유의할 점 |
|---|---|---|
| 작은 절단 셀로 들어가는 VOF 유량 · vof_vertex vof | [네 셀 순환 수송](../tools/vof_checks/vertex_cut.py) · [수지와 거절 검사](../tools/vof_checks/test_vertex_cut.py) | 작은 셀 체적에 맞춰 순환 유량을 정한 한 단계 검사다. 실유속에서 허용 시간 간격과 장시간 안정성은 미검증이다. |
| 두 원형 관의 온도 되먹임 · water_bore water_cht | [압력강하와 열수지](WATER_BORE.md) · [회귀 검사](../tools/species_checks/test_water_bore.py) | 고정 밀도에서 온수와 냉수의 국소 점도를 각각 축방향 평균한다. 입구 발달과 가변 밀도는 포함하지 않는다. |
| 위치가 어긋난 두 유로의 온도 되먹임 · water_aperture water_cht | [두 유로 열수지와 압손](WATER_APERTURE.md) · [회귀 검사](../tools/species_checks/test_water_aperture.py) | 고정 질량유량에서 국소 점도의 축방향 평균을 운동량에 반영한다. 절단면 열저항과 열유속의 독립 검증이 남아 있다. |
| 직선 유로의 원래 예측기와 온도 연성 · water_duct gyroid_native gyroid_steady water_cht | [예측기 24건의 오차와 경계 처리 비교](../evidence/native_duct.json) · [두 유로 기능 검사](WATER_DUCT.md) | 원래 예측기의 유체 면 증분과 입출구 가중치를 분리해 대조했다. 두 유로 온도 연성은 별도 3차원 Stokes 경로다. 자이로이드 압손과 가변 밀도는 추가 검증이 필요하다. |
| 평판 두 유로의 온도–점도–유량 되먹임 · water_shear water_cht | [압력 구동과 지정 질량유량의 교차 확인](WATER_SHEAR.md) · [기능 검사](../tools/species_checks/test_water_shear.py) | 고정 밀도와 완전 발달 유동 가정으로 각 유로의 행별 평균 점도를 갱신한다. 실제 3차원 유로의 압력 보정과 곡면의 벽 전단 검증이 남아 있다. |
| 온도 의존 물성의 곡면 열교환기 연결 · water_cht gyroid_cut_cht | [원형 유로 두 개의 열수지, 역류와 반복해법](../tools/species_checks/test_water_energy.py) · [검사 조건](WATER_ENERGY.md) | 유량을 지정한 소형 절단 격자다. 실제 열교환기의 열량과 압력손실에 대한 적용 검증은 별개다. |
| 전단 보정과 동적 접촉각 연성 · vof_depth vof_dynamic vof_flow | [평면 PLIC 수송과 구면 운동량 한 단계](../tools/vof_checks/test_wall_shear.py) · [각도와 속도 반응](../evidence/wall_shear.json) | 두 분율장을 지정했다. 평면에서 최대 오차는 기존 공통 셀 추정보다 커졌고 두 행 외삽이 더 정확했다. 미끄럼 모델과 장시간 연성은 미검증이다. |
| 공통 절단 셀의 속도와 동적 접촉각 · vof_paired vof_dynamic vof_flow | [평면 이송과 구면 운동량 검사](../tools/vof_checks/test_curved_contact.py) · [단일 시간 단계 결과](../evidence/curved_contact.json) | 과거 두 분율장을 지정했다. 고정 접촉선의 전단 시험은 평균 0.956 mm/s의 허위 속도가 남았다. 장시간 운동과 물성별 응답은 미검증이다. |
| 구형 초기 조건의 VOF 반전 수송 · vof_ball vof_footprint vof | [24단계 이송 검사](../tools/vof_checks/test_contact_step.py) · [시간 구간 비교](../tools/vof_checks/contact_step.py) | 유속과 접촉각을 지정했다. 네 단계 이상을 묶은 두 시험에서는 속도를 반전한 직후 접촉선 방향이 모두 틀렸다. 실제 운동량 반응은 별도 검증한다. |
| 접촉선 이력과 유동 연성 · vof_footprint vof_flow | [VOF 수송과 표면장력 응답](../tools/vof_checks/test_footprint.py) · [재현 코드](../tools/vof_checks/footprint.py) | 두 시각의 체적분율을 이용한 짧은 기능 검사다. 실제 재료의 접촉각과 장시간 연성 안정성은 미검증이다. |
| 동적 접촉각과 유동 연성 · vof_dynamic vof_wetting vof_flow | [면 유량·체적 수송·운동량 검사](../tools/vof_checks/test_dynamic_wetting.py) · [평면과 구면의 액적](../tools/vof_checks/dynamic_wetting.py) | 기판은 고정돼 있다. 벽 부근 유속으로 접촉선 속도를 근사하며 정지 액적의 수치 유동에도 반응한다. 이동 벽 전단, 접촉선 이력 및 실제 접촉선 속도는 미검증이다. |
| 이동 습윤면 · moving_wet | [냉·온면과 재시작](../tools/species_checks/test_moving_wet.py) | 이동 경계에서의 국소 응축량과 물·에너지 수지 |
| 열유동 물성 · density_law physical_cht | [합성 밀도표](../tools/vof_checks/density_pair.py) | 실제 유체의 압력, 온도 범위와 상변화 경계 |
| VOF 증발·응축 · vof_phase phase_initial phase_interval phase_balance gas_layer | [잠열과 증기 수지](../tools/vof_checks/test_phase_balance.py) · [시간 분할](../tools/vof_checks/test_phase_interval.py) · [기상 확산층](../tools/vof_checks/test_gas_layer.py) | 공통 온도, 일정 기체 밀도, 벤트 위치와 격자 정렬에 따른 증발률 민감도 |
| 회전 자유표면 · vof_rotor rotor_balance rotor_history | [회전 반전과 증발](../tools/vof_checks/spin.py) · [교반날개](../tools/vof_checks/impeller.py) · [토크 수지](../tools/vof_checks/test_rotor_history.py) | 고정 축대칭 벽 또는 회전 좌표계의 범위다. 임의 이동체 및 실제 액면 높이와 토크는 별도 검증한다. |
| 상태 파일 저장 · atomic_io | [일시적 파일 잠금과 기록 오류 시험](../tools/test_atomic_io.py) · [재시도 결과](../evidence/status_io_checks.json) | 상태 파일 갱신과 오류 처리만 확인한다. 유동 및 열전달 수렴은 별도로 판정한다. |
| 농도·점도·회전 연성 · coating | [성분 수지와 응력 피드백](../tools/vof_checks/test_coating.py) · [짧은 회전 시험](../evidence/coating_checks.json) | 같은 초기 점도의 비교가 필요하다. 열별 건조 환산량에는 부유 액적도 포함되며 기판 고화막의 측정치로 쓸 수 없다. |
| 열·농도 마랑고니 응력 연성 · marangoni vof_phase coating | [곡면 위 액적 한 스텝](../tools/vof_checks/test_marangoni.py) · [모델과 한계](MARANGONI.md) | 농도에 따른 부호와 유동 반응, 수지 확인 단계다. 실제 용액의 계수, 얇은 막에서의 구배와 접촉선, 장시간 안정성을 확인한다. |
| 회전·증발·표면장력 연성 · vof_film vof_rotor coating marangoni | [정지·정회전·역회전과 시간 간격](WETTED_FILM.md) · [기능 검사](../tools/vof_checks/test_film.py) | 30 µs 시험의 액막 두께는 한 셀보다 작다. 두께 방향 온도와 농도 구배, 건조 시간, 실제 코팅 균일도는 미검증이다. |
| 평탄 액막의 확산·증발 연결 · coating vof_phase | [용질 질량과 에너지 수지](../tools/vof_checks/test_film_diffusion.py) | 증발 한 단계만 확인했다. 수직 온도 분포와 계면 농도, 증발률 정확도는 별도 검증한다. |
| 직렬 열저항과 증발 연결 · film_heat phase_balance vof_flow | [기상 순환과 정지 초기 조건](../tools/vof_checks/film_thermal.py) · [국소 수지](../tools/vof_checks/test_film_thermal.py) | 정지 기체 시험 4건 중 3건이 압력 투영에서 거절됐다. 기상 순환을 준 4건은 단일 단계 수지 검사다. 장시간 안정성과 증발률은 미검증이다. |
| 압력 보정과 상변화 연결 · vof_flow vof_phase phase_balance | [기본 경로와 격리 후보 및 선택 기능 비교](../tools/vof_checks/pressure_refinement.py) · [연속성과 국소 수지 검사](../tools/vof_checks/test_pressure_refinement.py) | 선택 기능으로 정지 4건과 순환 4건이 한 단계 검사를 통과했다. 장시간 증발량과 잠열에 의한 계면 온도 변화는 미검증이다. |
| 잠열과 증기 평형의 연성 · film_heat vof_phase phase_balance | [응축과 증발 방향 및 국소 수지](../tools/vof_checks/test_film_jump.py) · [시간 간격과 격자 위치](../tools/vof_checks/film_jump.py) | 선택 기능으로 면과 혼합 셀에서 한 단계씩 검사했다. H/Δy = 4.001에서 최상단 혼합 셀의 기체 비율이 0.1%로 작고 시간 간격에 민감하다. 장시간 안정성과 실제 코팅은 미검증이다. |
| 기상 확산과 상변화 연성 · film_vapor vof_phase phase_balance | [100 ns 동일 시각·면 전환·국소 수지](../tools/vof_checks/test_film_vapor.py) · [재현 코드](../tools/vof_checks/film_vapor.py) | 새 경로 42건 중 3건은 평탄성 검사로 중단됐다. 면 전환 직전과 직후 차이가 남으며 회전막 및 장시간 증발량은 미검증이다. |
| 평면 액막의 측면 대칭 조건 · vof_film vof_flow vof_phase | [측벽별 100 ns 추적](../tools/vof_checks/film_planarity.py) · [수지 및 거절 사유 검사](../tools/vof_checks/test_film_planarity.py) | 고정된 무미끄럼 측벽에서 기존 3건의 중단을 재현했다. 별도 측면 대칭 조건은 42건 완료했다. 실물 측벽 조건을 대칭으로 바꿔 대체할 수 없다. |
| 입자 부착과 열오염 · particles contact_precision | [접촉 위치](../tools/vof_checks/test_contacts_mapped.py) · [오염 민감도](../tools/vof_checks/fouling.py) | 일방향 수송과 완전 부착 가정이다. 실제 재비산과 막힘에 따른 유동 변화는 확인되지 않았다. |
| 계면 및 점도 후보 연산자 · phase_contact vof_phase_band rheology_acceleration | [접합부](../tools/vof_checks/test_junction_band.py) · [점도 반복](../tools/vof_checks/test_viscosity_iteration.py) | 격리된 후보 코드의 결과다. 실제로 선택한 연산자와 소스 버전을 확인한다. |
| 압력 기저와 연결성 · pressure_basis sheet_audit | [선택 가능한 단품 계산 경로](../tools/run_cpu_loop_component.py) | 새 절단 셀 배치에 대한 독립 검증 예제 미확보. 유로 연결, 고립 셀, 기저 순위와 질량 결손을 점검한다. |

## 작업 인계

- 입력 유량, 압력 기준, 물성, 격자, 시간 간격과 경계조건을 해당 예제와 대조한다. 단품과 시스템의 압손·열량을 구분한다.
- 기능 예제만 있어도 사용하고 수정할 수 있다. 새 조건을 해석할 때 해당 수지와 민감도, 사용한 Git 커밋을 남기고 비교하지 못한 항목을 결과와 함께 설명한다.
- 새 적용 사례나 독립 비교가 생기면 해당 행에 재현 코드와 오차 기록을 연결한다. 예전 커밋의 결과는 현재 수정본을 다시 계산했다는 뜻이 아니다.
- [실행 안내](EXTENSIONS.md) · [농도와 증기압 모델](COATING.md) · `python tools/validation_status.py coating`으로 특정 모듈의 행을 찾을 수 있다.
