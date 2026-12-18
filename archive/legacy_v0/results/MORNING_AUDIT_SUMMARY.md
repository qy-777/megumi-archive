# 晨起总审计 · PASS

主种子 20261215。阶段耗时为受控子进程累计，峰值为 PyTorch 已分配显存。全流程墙钟 418.1 秒。

|检查点|状态|秒|峰值 MiB|范围|
|---|---|---:|---:|---|
|CP-0|PASS|123.7|534.3|引擎与历史回归|
|CP-1|PASS|38.0|73.8|基准扩展|
|CP-2A|PASS|32.5|77.1|科层锚点与主设计|
|CP-2B|PASS|72.5|77.5|科层扩展|
|CP-3|PASS|121.5|534.7|文件完整性与回归|

## 统计证据与边界


## 主要发现

- suite_g 中，u_win 的最大绝对 Tier-1 主效应来自 prior_bias_A，高减低 +0.15002，下尾 CVaR-10% 差 +0.13810。
- suite_h 中，u_stab 的最大绝对 Tier-1 主效应来自 skew_dir，高减低 -0.07867，下尾 CVaR-10% 差 -0.08318。
- h_a 中，u_conceal 的最大绝对 Tier-1 主效应来自 audit_vis，高减低 -0.18584。
- h_i 中，u_merit_promo 的最大绝对 Tier-1 主效应来自 content_vis，高减低 +0.06258，下尾 CVaR-10% 差 -0.05838。

## 竞争基准

接线检查 17/17。

|轮次|调整参数|主效用|资源|稳定或信任|分心或越级|粉饰|熔断|未通过|
|---|---|---:|---:|---:|---:|---:|---:|---|
|0|budget=12 response_bonus=0.1 fuse_threshold=0.74|0.427409|0.308664|0.740296|0.265036|—|0.35658|通过|

锚点下尾 CVaR-10% 为 u_win 0.21005，u_res 0.13211，u_stab 0.63118，u_distract 0.01285。归一化遗憾降幅 98.10%。

suite_h 全网格对比范围 [-0.44216, +0.02551]。

[suite_h 相面](megumi_n8_t8_ext/suite_h/surface.md) 按格点线性插值。fuse_threshold=0.74，asym_hyst_ratio=1.4622；fuse_threshold=0.73444，asym_hyst_ratio=1
因子设计的熔断触发率为 21.35%。

**同时性成本**，按替代时序减同时决策报告，各维保留原符号。

- timing / T0_simultaneous，simultaneous_collision_rate +0.03543，miscoordination_rate +0.33740，policy_entropy_mean +0.62805，delta_u_win +0.00000，delta_u_res +0.00000，delta_u_stab +0.00000，delta_u_distract +0.00000
- timing / T1_hierarchical_seq，simultaneous_collision_rate +0.03307，miscoordination_rate +0.34029，policy_entropy_mean +0.62700，delta_u_win -0.00005，delta_u_res +0.00248，delta_u_stab -0.00364，delta_u_distract -0.00041
- timing / T2_peer_staggered，simultaneous_collision_rate +0.00748，miscoordination_rate +0.32783，policy_entropy_mean +0.63738，delta_u_win -0.00019，delta_u_res -0.01136，delta_u_stab +0.00248，delta_u_distract +0.00789

[视界与绑定](megumi_n8_t8_ext/suite_i/horizon.md) · [偏好对照](megumi_n8_t8_ext/suite_i/preferences.md)

### 双口径 OOS（全量）

零扰动复求四维最大绝对差 0。两档四维平均绝对斜率为 0.0238574 / 0.0215641。

|档位|指标|平均绝对斜率|相关系数|平均绝对响应|2 × 配对均值标准误|
|---|---|---:|---:|---:|---:|
|local|u_win|0.02678|0.501438|0.000358484|2.06579e-05|
|local|u_res|0.0257385|0.982477|0.000344543|1.46633e-05|
|local|u_stab|0.00929804|-0.753252|0.000124466|8.7444e-06|
|local|u_distract|0.033613|-0.989279|0.000449953|1.58926e-05|
|stress|u_win|0.0190251|0.392318|0.00103528|4.075e-05|
|stress|u_res|0.0254435|0.994525|0.00138455|2.86449e-05|
|stress|u_stab|0.00843687|-0.764385|0.000459107|1.74178e-05|
|stress|u_distract|0.0333508|-0.997315|0.00181484|3.10887e-05|

|档位|维度|环境数|Oracle 减固定策略均值|最大绝对差|保持率均值|固定 / Oracle 均值|
|---|---|---:|---:|---:|---:|---:|
|local|u_win|50|-1.25553e-05|0.000373485|1.00011|1.00003|
|local|u_res|50|-0.00102597|0.0164506|1.00021|1.00447|
|local|u_stab|50|+0.000394036|0.00413227|0.999968|0.999474|
|local|u_distract|50|-0.00100797|0.0034647|0.999692|1.00385|
|stress|u_win|50|-5.28956e-05|0.00121368|0.999789|1.00012|
|stress|u_res|50|+0.00362669|0.0651778|0.999484|1.00652|
|stress|u_stab|50|+0.00161856|0.0118416|1.00009|0.997925|
|stress|u_distract|50|+0.00181069|0.0134506|1.00072|0.993887|

保持率是固定策略在扰动与基准环境下的比率。Oracle 为同预算重新训练的采样策略，不能视作每维上界。

最大响应维度 u_distract，方向一致性 True，闸门 PASS。单边退化平均弹性 0.109738。[逐环境、保持率与 Oracle](megumi_n8_t8_ext/oos/oos.csv) · [单边记录](megumi_n8_t8_ext/oos/oos_unilateral.csv)

## 科层组织

接线检查 29/29。

|轮次|调整参数|主效用|资源|稳定或信任|分心或越级|粉饰|熔断|未通过|
|---|---|---:|---:|---:|---:|---:|---:|---|
|0|bypass_exemption=0.45 fake_boost=0.12 fuse_threshold=0.62|0.57505|0.474186|0.718771|0.25048|0.0450827|0.0361176|u_conceal, fuse_trigger_rate|
|1|bypass_exemption=0.45 fake_boost=0.257213 fuse_threshold=0.667499|0.577215|0.411398|0.682233|0.23683|0.412812|0.382172|通过|

锚点下尾 CVaR-10% 为 u_merit_promo 0.44464，u_res 0.33703，u_trust 0.60344，u_escalation 0.11281。归一化遗憾降幅 99.09%。

### 折叠中层相对于完整模型

|人数|期数|KL|TVD|加速倍数|
|---|---|---:|---:|---:|
|8|16|0.0121449|0.0554142|1.172|
|8|24|0.0100316|0.0523861|1.214|
|16|16|0.00678093|0.0307049|1.196|
|16|24|0.0120642|0.0459666|1.229|
|32|16|0.00441323|0.0290698|1.187|
|32|24|0.00909555|0.0398498|1.204|

[所有约简及四维偏差](bureaucracy_n8_t16/h_e/reduction.md)。分布差异仅对应当前策略、分箱与样本，不证明所有策略下不可约简。

h_i 全网格对比范围 [-0.10181, -0.05062]。

[h_i 相面](bureaucracy_n8_t16/h_i/surface.md) 按格点线性插值。两个方向均未发现符号翻转。
因子设计的熔断触发率为 49.49%。

**同时性成本**，按替代时序减同时决策报告，各维保留原符号。

- timing / T0_simultaneous，simultaneous_collision_rate +0.05800，miscoordination_rate +0.44170，policy_entropy_mean +0.65606，delta_u_merit_promo +0.00000，delta_u_res +0.00000，delta_u_trust +0.00000，delta_u_escalation +0.00000
- timing / T1_hierarchical_seq，simultaneous_collision_rate +0.05737，miscoordination_rate +0.42771，policy_entropy_mean +0.66284，delta_u_merit_promo +0.00660，delta_u_res -0.00496，delta_u_trust -0.00365，delta_u_escalation -0.00748
- timing / T2_peer_staggered，simultaneous_collision_rate +0.00000，miscoordination_rate +0.44487，policy_entropy_mean +0.65881，delta_u_merit_promo +0.00052，delta_u_res -0.03005，delta_u_trust +0.00017，delta_u_escalation +0.04017
- crowded / T0_simultaneous，simultaneous_collision_rate +0.03064，miscoordination_rate +0.34052，policy_entropy_mean +0.64377，delta_u_merit_promo +0.00000，delta_u_res +0.00000，delta_u_trust +0.00000，delta_u_escalation +0.00000
- crowded / T1_hierarchical_seq，simultaneous_collision_rate +0.02955，miscoordination_rate +0.32901，policy_entropy_mean +0.66263，delta_u_merit_promo +0.00664，delta_u_res -0.00648，delta_u_trust -0.00523，delta_u_escalation -0.01238
- crowded / T2_peer_staggered，simultaneous_collision_rate +0.00000，miscoordination_rate +0.34782，policy_entropy_mean +0.65360，delta_u_merit_promo +0.00043，delta_u_res -0.05034，delta_u_trust -0.00045，delta_u_escalation +0.06130

[视界与绑定](bureaucracy_n8_t16/h_x/horizon.md) · [偏好对照](bureaucracy_n8_t16/h_x/preferences.md)

五初值跨组标准差为 u_merit_promo 0.00013，u_res 0.00040，u_trust 0.00015，u_escalation 0.00090，u_conceal 0.00078。未超过分叉提示线，不证明唯一性。

### 双口径 OOS（全量）

零扰动复求四维最大绝对差 0。两档四维平均绝对斜率为 0.105998 / 0.105487。

|档位|指标|平均绝对斜率|相关系数|平均绝对响应|2 × 配对均值标准误|
|---|---|---:|---:|---:|---:|
|local|u_merit_promo|0.262885|0.996909|0.00351905|2.69556e-05|
|local|u_res|0.0124605|0.99098|0.0001668|4.75308e-06|
|local|u_trust|0.110479|0.998005|0.0014789|1.38536e-05|
|local|u_escalation|0.0381675|-0.99032|0.000510921|8.38957e-06|
|stress|u_merit_promo|0.260238|0.997143|0.0141613|5.33175e-05|
|stress|u_res|0.0125722|0.995127|0.000684136|9.29536e-06|
|stress|u_trust|0.110373|0.997999|0.00600613|2.73122e-05|
|stress|u_escalation|0.0387644|-0.995069|0.00210943|1.65308e-05|

|档位|维度|环境数|Oracle 减固定策略均值|最大绝对差|保持率均值|固定 / Oracle 均值|
|---|---|---:|---:|---:|---:|---:|
|local|u_merit_promo|50|-0.000120437|0.00225606|1.00112|1.00023|
|local|u_res|50|-0.000300606|0.00482612|1.00008|1.00077|
|local|u_trust|50|+0.000156697|0.000656127|1.00039|0.99977|
|local|u_escalation|50|+0.000286512|0.00589752|0.999635|0.998955|
|stress|u_merit_promo|50|-0.000196529|0.00857656|0.997775|1.00064|
|stress|u_res|50|+0.000674023|0.0169568|0.999824|0.999038|
|stress|u_trust|50|+0.000420416|0.0019305|0.999231|0.999375|
|stress|u_escalation|50|-0.000347576|0.0190845|1.00092|1.00352|

保持率是固定策略在扰动与基准环境下的比率。Oracle 为同预算重新训练的采样策略，不能视作每维上界。

最大响应维度 u_merit_promo，方向一致性 True，闸门 PASS。单边退化平均弹性 0.239112。[逐环境、保持率与 Oracle](bureaucracy_n8_t16/oos/oos.csv) · [单边记录](bureaucracy_n8_t16/oos/oos_unilateral.csv)

## 审计口径

使用相同参数、训练种子、折扣和系综平均方式复求 Oracle。局部与压力档逐环境配对，按绝对响应均值除以绝对保真度变化均值计斜率。方向采用过原点斜率符号，配对 MC-SE 只计模拟误差。单边探针仅修改主角链路，禁止将本次经验斜率外推为数学上界。
相变曲面检查两轴相邻网格点，竞争以熔断率减 0.5 为对比，科层以如实率减粉饰率为对比。未观测到过零不代表全域不存在相变。时序差为配对点估计，未做显著性检验。下表 q 显示 0 表示浮点下溢。

## 全部 Tier-1 结果（462 项）

效应为高水平减低水平，H-F 为估计偏差造成的损失差。分套、分均值与下尾表校正。CVaR 是下尾，不代表每个维度的最坏情形。

|套件|指标|因子|效应|BH q|Lenth p|
|---|---|---|---:|---:|---:|
|suite_g|u_win|M_src_attr|+0.139153|0|1.1564e-26|
|suite_g|u_win|asym_vis_A|+0.102171|0|7.33893e-24|
|suite_g|u_win|asym_budget_A|+0.00838119|8.9142e-24|0.000279387|
|suite_g|u_win|prior_bias_A|+0.150019|0|2.39787e-27|
|suite_g|u_win|hysteresis|-0.00575608|2.02725e-12|0.00698679|
|suite_g|u_res|content_vis|-0.212141|0|6.3392e-26|
|suite_g|u_res|M_src_attr|+0.0298848|1.07649e-99|5.81131e-09|
|suite_g|u_res|asym_vis_A|-0.013889|3.53455e-30|0.000273425|
|suite_g|u_res|asym_budget_A|+0.197191|0|2.91924e-25|
|suite_g|u_res|M_kernel|+0.0242309|6.72229e-74|1.818e-07|
|suite_g|u_res|Q|-0.057433|2.28254e-212|2.92734e-14|
|suite_g|u_res|crowd_coef|-0.0212915|1.02504e-60|1.28451e-06|
|suite_g|u_stab|content_vis|-0.0959848|0|2.75195e-30|
|suite_g|u_stab|meta_fp|+0.0269768|4.96727e-195|8.39512e-19|
|suite_g|u_stab|asym_vis_A|-0.0231019|1.26823e-165|2.0082e-17|
|suite_g|u_stab|asym_budget_A|+0.00577517|4.24187e-21|2.03733e-06|
|suite_g|u_stab|R_kernel|-0.00703749|1.26053e-29|1.02328e-07|
|suite_g|u_stab|M_kernel|+0.105471|0|3.81463e-31|
|suite_g|u_stab|Q|-0.00585753|1.27829e-21|1.66268e-06|
|suite_g|u_distract|content_vis|-0.0479561|5.56755e-145|5.05381e-18|
|suite_g|u_distract|meta_fp|+0.00969443|5.97148e-12|1.46486e-05|
|suite_g|u_distract|M_src_attr|+0.0199579|4.12311e-41|1.50375e-10|
|suite_g|u_distract|asym_vis_A|-0.0105935|6.49981e-14|4.48079e-06|
|suite_g|u_distract|asym_budget_A|-0.0393474|1.91048e-113|2.8321e-16|
|suite_g|u_distract|R_kernel|-0.0603706|6.07942e-187|4.43646e-20|
|suite_g|u_distract|Q|-0.0231339|2.90933e-52|9.66541e-12|
|suite_g|u_distract|crowd_coef|+0.00625735|8.51342e-06|0.00161884|
|suite_g|contact_rate|content_vis|-0.0187763|0|1.44364e-14|
|suite_g|contact_rate|asym_vis_A|+0.126261|0|1.06525e-31|
|suite_g|contact_rate|R_kernel|-0.00864562|4.03717e-268|2.50067e-08|
|suite_g|contact_rate|M_kernel|-0.00636428|1.84967e-203|2.78186e-06|
|suite_g|contact_rate|crowd_coef|-0.0180489|0|3.15872e-14|
|suite_g|simultaneous_collision_rate|content_vis|+0.0380627|0|4.44665e-19|
|suite_g|simultaneous_collision_rate|meta_fp|-0.0136376|6.97356e-119|2.65758e-10|
|suite_g|simultaneous_collision_rate|M_src_attr|-0.0135959|2.00216e-118|2.80901e-10|
|suite_g|simultaneous_collision_rate|asym_budget_A|-0.007144|5.22752e-46|8.19263e-06|
|suite_g|simultaneous_collision_rate|prior_bias_A|-0.00375206|2.2218e-15|0.0057341|
|suite_g|simultaneous_collision_rate|R_kernel|+0.0381883|0|4.15518e-19|
|suite_g|simultaneous_collision_rate|Q|+0.018872|3.17463e-174|5.92262e-13|
|suite_g|simultaneous_collision_rate|hysteresis|+0.0188693|3.30042e-174|5.93895e-13|
|suite_g|miscoordination_rate|content_vis|-0.643945|0|5.41985e-36|
|suite_g|miscoordination_rate|meta_fp|-0.0147344|1.09664e-42|0.000152308|
|suite_g|miscoordination_rate|M_src_attr|+0.0150313|4.16819e-44|0.0001221|
|suite_g|miscoordination_rate|R_kernel|+0.0417009|1.41195e-178|1.55198e-11|
|suite_g|miscoordination_rate|M_kernel|-0.0499314|5.16217e-214|4.96236e-13|
|suite_g|miscoordination_rate|Q|-0.0177964|7.94952e-58|1.60161e-05|
|suite_g|miscoordination_rate|crowd_coef|+0.0264253|3.86091e-103|4.88913e-08|
|suite_g|policy_entropy_mean|content_vis|+0.207772|0|5.01717e-24|
|suite_g|policy_entropy_mean|asym_budget_A|+0.0513043|6.38453e-117|1.00334e-11|
|suite_g|policy_entropy_mean|R_kernel|+0.222408|0|1.21221e-24|
|suite_g|policy_entropy_mean|M_kernel|+0.0773125|5.82305e-188|3.36458e-15|
|suite_g|policy_entropy_mean|Q|+0.0276791|2.99195e-47|4.2776e-07|
|suite_g|policy_entropy_mean|crowd_coef|+0.0203159|3.40458e-28|3.07367e-05|
|suite_g|fuse_trigger_rate|content_vis|-0.284103|0|1.55899e-32|
|suite_g|fuse_trigger_rate|meta_fp|-0.0259776|4.41411e-39|2.96332e-11|
|suite_g|fuse_trigger_rate|M_src_attr|-0.0251241|5.81127e-37|5.51234e-11|
|suite_g|fuse_trigger_rate|asym_vis_A|-0.0205109|3.20628e-26|2.13249e-09|
|suite_g|fuse_trigger_rate|asym_budget_A|+0.0212534|7.41848e-28|1.14118e-09|
|suite_g|fuse_trigger_rate|R_kernel|+0.0238862|5.7888e-34|1.39643e-10|
|suite_g|fuse_trigger_rate|M_kernel|-0.276635|0|2.72599e-32|
|suite_g|fuse_trigger_rate|Q|+0.0519732|4.2178e-111|3.5268e-17|
|suite_g|fuse_trigger_rate|crowd_coef|+0.0225886|6.73011e-31|3.84729e-10|
|suite_g|mask_rate|content_vis|-0.00967838|9.30077e-127|1.21893e-13|
|suite_g|mask_rate|meta_fp|-0.00401447|5.49051e-34|7.13291e-07|
|suite_g|mask_rate|M_src_attr|-0.00420717|9.01572e-37|3.51201e-07|
|suite_g|mask_rate|asym_budget_A|-0.0812076|0|9.89897e-33|
|suite_g|mask_rate|prior_bias_A|-0.00196941|5.24401e-10|0.00261132|
|suite_g|mask_rate|R_kernel|-0.0621565|0|2.69547e-30|
|suite_g|mask_rate|Q|+0.00774061|1.99389e-94|9.03974e-12|
|suite_g|mask_rate|hysteresis|+0.00651981|9.30639e-74|2.18124e-10|
|suite_g|lock_rate|content_vis|-0.57393|0|7.90743e-43|
|suite_g|lock_rate|meta_fp|-0.00725361|5.58717e-14|2.42522e-05|
|suite_g|lock_rate|asym_vis_A|+0.01073|1.68351e-27|8.80238e-08|
|suite_g|lock_rate|M_kernel|-0.0346487|8.21948e-155|2.31677e-17|
|suite_g|lock_rate|Q|-0.0192966|2.76399e-71|2.59757e-12|
|suite_g|contact_only|content_vis|-0.740786|0|1.07636e-65|
|suite_g|contact_only|meta_fp|+0.0465812|0|1.82908e-40|
|suite_g|contact_only|M_src_attr|+0.000791311|4.80229e-82|1.52456e-05|
|suite_g|contact_only|asym_vis_A|+0.0534299|0|1.02655e-41|
|suite_g|contact_only|crowd_coef|-0.00137608|3.14514e-166|3.21486e-09|
|suite_g|full_content|content_vis|+0.724075|0|4.42985e-48|
|suite_g|full_content|asym_vis_A|+0.0578317|0|4.69459e-25|
|suite_g|full_content|R_kernel|-0.00783528|1.26622e-275|5.51082e-08|
|suite_g|full_content|M_kernel|-0.00569195|1.28377e-207|6.4977e-06|
|suite_g|full_content|crowd_coef|-0.0147909|0|5.83167e-13|
|suite_g|wrong_source|content_vis|+0.108865|0|1.85024e-42|
|suite_g|wrong_source|meta_fp|-0.000855784|3.31822e-142|0.00413794|
|suite_g|wrong_source|M_src_attr|+0.108865|0|1.85024e-42|
|suite_g|wrong_source|asym_vis_A|+0.0064482|0|7.78075e-17|
|suite_g|wrong_source|R_kernel|-0.000855784|3.31822e-142|0.00413794|
|suite_g|wrong_source|crowd_coef|+0.0064482|0|7.78075e-17|
|suite_g|honest_rate|content_vis|+0.716446|0|2.04175e-33|
|suite_g|honest_rate|M_src_attr|-0.0137289|2.07148e-31|0.00840474|
|suite_g|honest_rate|asym_vis_A|+0.0310703|4.07385e-110|1.61549e-06|
|suite_g|honest_rate|R_kernel|-0.0525512|1.39032e-201|2.86841e-10|
|suite_g|honest_rate|crowd_coef|-0.0193507|3.11992e-55|0.000512524|
|suite_g|flow_value|content_vis|-0.00792614|3.36261e-05|0.000221154|
|suite_g|flow_value|meta_fp|+0.00813782|2.0496e-05|0.000166527|
|suite_g|flow_value|M_src_attr|+0.00743386|0.000101316|0.000428273|
|suite_g|flow_value|asym_vis_A|-0.00835266|1.23509e-05|0.000124928|
|suite_g|flow_value|asym_budget_A|-0.0836623|1.36325e-190|9.28357e-23|
|suite_g|flow_value|R_kernel|-0.041481|8.71643e-80|1.74448e-16|
|suite_g|flow_value|Q|-0.0198227|3.5888e-24|2.87474e-10|
|suite_g|cvar_u_win|content_vis|-0.08453|0|1.21785e-20|
|suite_g|cvar_u_win|asym_vis_A|+0.107664|0|8.02614e-23|
|suite_g|cvar_u_win|prior_bias_A|+0.138099|0|4.46606e-25|
|suite_g|cvar_u_win|Q|+0.00999762|1.63419e-48|0.000253853|
|suite_g|cvar_u_win|crowd_coef|+0.0124461|2.00534e-68|1.99827e-05|
|suite_g|cvar_u_res|content_vis|-0.289083|0|1.93197e-22|
|suite_g|cvar_u_res|meta_fp|-0.0213588|1.56808e-69|0.0030275|
|suite_g|cvar_u_res|asym_budget_A|+0.188781|0|1.29853e-18|
|suite_g|cvar_u_res|Q|-0.0291577|3.6128e-108|0.00016464|
|suite_g|cvar_u_res|crowd_coef|-0.0339896|1.71512e-131|2.7457e-05|
|suite_g|cvar_u_stab|content_vis|-0.237876|0|5.22055e-36|
|suite_g|cvar_u_stab|meta_fp|+0.0222471|1.01623e-105|1.20355e-14|
|suite_g|cvar_u_stab|asym_vis_A|-0.024612|1.56934e-120|1.59882e-15|
|suite_g|cvar_u_stab|R_kernel|-0.00986787|5.90064e-30|3.97982e-08|
|suite_g|cvar_u_stab|M_kernel|+0.134583|0|8.08177e-31|
|suite_g|cvar_u_stab|Q|-0.0072928|8.51682e-18|3.90571e-06|
|suite_g|cvar_u_distract|content_vis|-0.0701117|3.13679e-110|4.22462e-16|
|suite_g|cvar_u_distract|meta_fp|+0.0138623|6.34134e-08|0.000244784|
|suite_g|cvar_u_distract|M_src_attr|+0.0118209|3.84386e-06|0.00115402|
|suite_g|cvar_u_distract|asym_vis_A|-0.0132342|2.29019e-07|0.000394631|
|suite_g|cvar_u_distract|asym_budget_A|-0.104533|2.77195e-177|1.20622e-19|
|suite_g|cvar_u_distract|R_kernel|-0.0626959|7.77373e-95|3.99287e-15|
|suite_g|cvar_u_distract|Q|-0.0202188|4.40816e-15|2.25902e-06|
|suite_h|u_win|skew_dir|-0.0146562|3.30596e-13|8.60437e-05|
|suite_h|u_win|prior_stickiness|+0.0565439|7.5719e-66|1.08373e-07|
|suite_h|u_win|vis_asymmetry|-0.0385019|3.40788e-46|7.35753e-07|
|suite_h|u_res|skew_dir|+0.0336808|1.31256e-31|0.00167946|
|suite_h|u_res|prior_stickiness|+0.162728|1.23519e-115|8.24202e-07|
|suite_h|u_stab|skew_dir|-0.0786716|1.30942e-116|2.3015e-05|
|suite_h|u_stab|prior_stickiness|+0.0232334|7.75043e-48|0.00662887|
|suite_h|u_stab|vis_asymmetry|+0.027852|6.27052e-57|0.003067|
|suite_h|u_distract|skew_dir|-0.0270751|1.69383e-23|0.00408634|
|suite_h|u_distract|vis_asymmetry|-0.0443648|8.56468e-43|0.000438563|
|suite_h|contact_rate|prior_stickiness|+0.00944769|1.89036e-74|6.0259e-05|
|suite_h|contact_rate|vis_asymmetry|+0.464066|0|2.25682e-13|
|suite_h|simultaneous_collision_rate|skew_dir|-0.00800655|5.65517e-15|0.00241263|
|suite_h|simultaneous_collision_rate|prior_stickiness|-0.0390011|1.07927e-83|1.18567e-06|
|suite_h|simultaneous_collision_rate|vis_asymmetry|-0.0198272|2.17341e-47|3.35495e-05|
|suite_h|miscoordination_rate|skew_dir|-0.35812|1.44499e-153|9.7009e-10|
|suite_h|miscoordination_rate|prior_stickiness|+0.0644397|3.34876e-53|5.019e-06|
|suite_h|miscoordination_rate|vis_asymmetry|-0.220697|6.78065e-124|1.08992e-08|
|suite_h|policy_entropy_mean|prior_stickiness|-0.158127|4.86587e-109|5.78021e-05|
|suite_h|policy_entropy_mean|vis_asymmetry|-0.0674593|4.39234e-60|0.00309195|
|suite_h|fuse_trigger_rate|skew_dir|+0.271977|2.48416e-106|8.02569e-07|
|suite_h|fuse_trigger_rate|prior_stickiness|-0.0611994|6.12894e-29|0.00112238|
|suite_h|fuse_trigger_rate|vis_asymmetry|-0.0704512|2.25703e-34|0.00058572|
|suite_h|fuse_trigger_rate|fuse_threshold|+0.369894|7.13928e-125|1.73444e-07|
|suite_h|mask_rate|skew_dir|-0.0140972|2.1993e-37|0.000459124|
|suite_h|mask_rate|prior_stickiness|-0.027666|4.56537e-71|1.76927e-05|
|suite_h|mask_rate|vis_asymmetry|-0.0149907|4.67992e-40|0.000343645|
|suite_h|lock_rate|skew_dir|-0.175124|3.63528e-127|2.64629e-08|
|suite_h|lock_rate|vis_asymmetry|+0.403124|1.28337e-178|4.10444e-10|
|suite_h|full_content|prior_stickiness|+0.00898891|1.97945e-74|6.00931e-05|
|suite_h|full_content|vis_asymmetry|+0.440871|0|2.26734e-13|
|suite_h|wrong_source|prior_stickiness|+0.000361657|7.10324e-33|4.26829e-05|
|suite_h|wrong_source|vis_asymmetry|+0.0176512|6.70189e-261|1.63584e-13|
|suite_h|honest_rate|skew_dir|+0.384461|6.84443e-156|3.47195e-10|
|suite_h|honest_rate|prior_stickiness|-0.0729221|7.09061e-58|1.39394e-06|
|suite_h|honest_rate|vis_asymmetry|+0.234108|1.94094e-125|4.14335e-09|
|suite_h|cvar_u_win|skew_dir|-0.014133|6.03515e-21|5.24817e-05|
|suite_h|cvar_u_win|prior_stickiness|+0.0893421|1.31149e-112|5.53768e-09|
|suite_h|cvar_u_win|vis_asymmetry|+0.0287454|9.4249e-49|1.58345e-06|
|suite_h|cvar_u_res|prior_stickiness|+0.212808|2.11261e-142|1.32757e-06|
|suite_h|cvar_u_res|vis_asymmetry|+0.0415741|2.05854e-48|0.00331156|
|suite_h|cvar_u_stab|skew_dir|-0.083182|7.04451e-77|0.000301141|
|suite_h|cvar_u_distract|skew_dir|-0.0249161|1.02518e-24|0.00126304|
|suite_h|cvar_u_distract|prior_stickiness|-0.015766|6.70888e-13|0.00908709|
|suite_h|cvar_u_distract|vis_asymmetry|-0.0388906|3.46268e-42|0.000156402|
|h_a|u_merit_promo|p_am|+0.0102274|4.47596e-90|2.26985e-05|
|h_a|u_merit_promo|bypass_meta_vis|-0.00869788|3.63229e-71|0.000153275|
|h_a|u_merit_promo|audit_vis|+0.00610379|1.19004e-40|0.00400302|
|h_a|u_merit_promo|Q|+0.0208028|6.05014e-209|3.48862e-10|
|h_a|u_merit_promo|skew_dir|-0.0137265|1.18333e-132|3.71371e-07|
|h_a|u_merit_promo|peer_crowd_coef|-0.0123673|2.29897e-116|1.74452e-06|
|h_a|u_merit_promo|content_vis|+0.0333967|0|4.35074e-14|
|h_a|u_merit_promo|prior_bias|+0.0177161|1.65243e-177|5.88835e-09|
|h_a|u_res|p_am|+0.0163127|1.70745e-147|6.80287e-08|
|h_a|u_res|bypass_meta_vis|+0.00766672|2.17277e-51|0.00103501|
|h_a|u_res|audit_vis|+0.0115394|7.91716e-95|1.10195e-05|
|h_a|u_res|M_src_attr|+0.016914|8.78428e-154|3.77728e-08|
|h_a|u_res|peer_crowd_coef|+0.0401897|0|3.96203e-15|
|h_a|u_res|content_vis|+0.026839|1.41754e-244|1.03891e-11|
|h_a|u_res|budget_scale|+0.302614|0|2.54687e-33|
|h_a|u_res|fatigue|-0.05485|0|7.31327e-18|
|h_a|u_res|prior_bias|+0.0154004|8.68143e-138|1.69893e-07|
|h_a|u_trust|audit_vis|-0.0149519|0|3.27438e-06|
|h_a|u_trust|Q|+0.0082713|3.26947e-194|0.00231869|
|h_a|u_trust|hysteresis_asym|-0.0260491|0|4.12295e-10|
|h_a|u_trust|budget_scale|-0.0178691|0|2.35531e-07|
|h_a|u_trust|fatigue|+0.0185084|0|1.35853e-07|
|h_a|u_escalation|audit_vis|+0.0186242|1.23092e-176|4.33339e-05|
|h_a|u_escalation|M_src_attr|-0.0160921|3.61112e-150|0.000227377|
|h_a|u_escalation|skew_dir|+0.0211657|1.93449e-201|8.52772e-06|
|h_a|u_escalation|peer_crowd_coef|-0.0658513|0|2.54415e-14|
|h_a|u_escalation|content_vis|-0.0600165|0|1.58057e-13|
|h_a|u_escalation|budget_scale|+0.0503871|0|4.63093e-12|
|h_a|u_escalation|fatigue|-0.0249756|1.80625e-235|8.27614e-07|
|h_a|u_conceal|audit_vis|-0.185843|0|1.4285e-19|
|h_a|u_conceal|Q|+0.0209243|1.10053e-119|0.00129018|
|h_a|u_conceal|skew_dir|-0.0179893|5.38312e-98|0.00438936|
|h_a|u_conceal|hysteresis_asym|-0.0191505|1.22458e-106|0.00271396|
|h_a|u_conceal|content_vis|-0.105496|0|1.40748e-14|
|h_a|u_conceal|budget_scale|+0.1715|0|7.46477e-19|
|h_a|u_conceal|fatigue|-0.135626|0|9.03155e-17|
|h_a|u_conceal|prior_bias|-0.0347864|5.15002e-211|4.01564e-06|
|h_a|simultaneous_collision_rate|p_am|-0.00685469|2.49426e-149|0.00430236|
|h_a|simultaneous_collision_rate|audit_vis|+0.016059|0|2.29449e-07|
|h_a|simultaneous_collision_rate|M_src_attr|-0.00966648|1.58962e-214|0.000190702|
|h_a|simultaneous_collision_rate|skew_dir|+0.0071362|2.23638e-156|0.00316754|
|h_a|simultaneous_collision_rate|peer_crowd_coef|-0.0315101|0|1.5658e-12|
|h_a|simultaneous_collision_rate|content_vis|-0.00994578|2.26531e-220|0.000139741|
|h_a|simultaneous_collision_rate|budget_scale|+0.0255911|0|7.8981e-11|
|h_a|simultaneous_collision_rate|fatigue|-0.0142292|3.1391e-298|1.41357e-06|
|h_a|miscoordination_rate|skew_dir|+0.0120761|3.97825e-08|0.000116458|
|h_a|miscoordination_rate|content_vis|+0.085067|2.10085e-166|1.20233e-19|
|h_a|miscoordination_rate|budget_scale|+0.151244|5.99315e-285|7.72138e-25|
|h_a|miscoordination_rate|fatigue|-0.0681923|1.60074e-128|1.12609e-17|
|h_a|miscoordination_rate|prior_bias|+0.0117468|9.12597e-08|0.000158223|
|h_a|miscoordination_rate|mid_retaliation|-0.00758325|0.000560792|0.00740921|
|h_a|policy_entropy_mean|p_am|+0.0384888|1.19413e-184|3.30784e-05|
|h_a|policy_entropy_mean|audit_vis|+0.0613703|2.32006e-282|3.91669e-08|
|h_a|policy_entropy_mean|peer_crowd_coef|+0.0379725|4.58558e-182|3.90207e-05|
|h_a|policy_entropy_mean|content_vis|+0.371118|0|1.93879e-23|
|h_a|policy_entropy_mean|fatigue|-0.030052|4.23025e-140|0.000509943|
|h_a|policy_entropy_mean|mid_retaliation|+0.0254463|7.38137e-114|0.00227362|
|h_a|fuse_trigger_rate|audit_vis|+0.131534|0|6.11612e-10|
|h_a|fuse_trigger_rate|M_src_attr|+0.0394491|1.1764e-113|0.0042926|
|h_a|fuse_trigger_rate|Q|-0.05499|5.06838e-169|0.000215214|
|h_a|fuse_trigger_rate|hysteresis_asym|+0.147227|0|7.90371e-11|
|h_a|fuse_trigger_rate|budget_scale|+0.148014|0|7.16457e-11|
|h_a|fuse_trigger_rate|fatigue|-0.154867|0|3.09487e-11|
|h_a|mask_rate|audit_vis|-0.413592|0|2.20239e-36|
|h_a|mask_rate|meta_fp|+0.00732539|2.3493e-296|0.00125909|
|h_a|mask_rate|content_vis|+0.0101357|0|4.2041e-05|
|h_a|mask_rate|mid_retaliation|+0.0116623|0|6.98612e-06|
|h_a|lock_rate|p_am|+0.00424622|0|7.76638e-05|
|h_a|lock_rate|bypass_meta_vis|+0.0041627|5.10926e-310|9.7564e-05|
|h_a|lock_rate|skew_dir|-0.00327537|1.75632e-256|0.00111832|
|h_a|lock_rate|meta_fp|+0.0100752|0|1.34899e-10|
|h_a|lock_rate|content_vis|-0.574151|0|7.77893e-47|
|h_a|lock_rate|budget_scale|+0.00394385|9.95287e-298|0.000177776|
|h_a|lock_rate|fatigue|-0.00458862|0|3.06891e-05|
|h_a|contact_only|bypass_meta_vis|+0.0779509|0|9.20444e-25|
|h_a|contact_only|audit_vis|+0.0151781|0|1.82466e-10|
|h_a|contact_only|meta_fp|+0.201567|0|2.09898e-33|
|h_a|contact_only|peer_crowd_coef|-0.0177702|0|9.77695e-12|
|h_a|contact_only|content_vis|-0.0958603|0|1.22127e-26|
|h_a|contact_only|budget_scale|+0.0104198|0|1.14753e-07|
|h_a|contact_only|fatigue|-0.00656588|1.52077e-257|6.95105e-05|
|h_a|contact_only|prior_bias|-0.00447751|3.55705e-179|0.00291568|
|h_a|full_content|p_am|+0.0721767|0|2.8438e-18|
|h_a|full_content|bypass_meta_vis|-0.023577|1.7174e-223|6.6519e-09|
|h_a|full_content|audit_vis|+0.016713|6.69769e-157|1.54979e-06|
|h_a|full_content|M_src_attr|-0.0153706|2.08098e-142|5.03843e-06|
|h_a|full_content|Q|+0.0105101|1.01891e-86|0.00045286|
|h_a|full_content|skew_dir|-0.020487|4.42003e-195|6.86081e-08|
|h_a|full_content|peer_crowd_coef|-0.0294937|1.44484e-271|1.2572e-10|
|h_a|full_content|content_vis|+0.279869|0|1.57754e-30|
|h_a|full_content|budget_scale|+0.0288611|8.69155e-267|1.86772e-10|
|h_a|full_content|fatigue|-0.0135473|5.39253e-122|2.63225e-05|
|h_a|wrong_source|p_am|+0.0109014|0|3.88947e-13|
|h_a|wrong_source|bypass_meta_vis|-0.00307053|5.40045e-119|0.000220029|
|h_a|wrong_source|M_src_attr|+0.0396903|0|1.34592e-24|
|h_a|wrong_source|skew_dir|-0.00281456|3.21954e-106|0.000534479|
|h_a|wrong_source|peer_crowd_coef|-0.00392307|1.18151e-159|1.2011e-05|
|h_a|wrong_source|content_vis|+0.0396903|0|1.34592e-24|
|h_a|wrong_source|budget_scale|+0.00416342|1.71578e-170|5.42597e-06|
|h_a|honest_rate|bypass_meta_vis|-0.0228917|4.06184e-129|0.000566951|
|h_a|honest_rate|audit_vis|+0.15597|0|5.34227e-18|
|h_a|honest_rate|skew_dir|-0.0179717|5.75837e-94|0.00445514|
|h_a|honest_rate|peer_crowd_coef|+0.0517385|5.03701e-290|8.64712e-09|
|h_a|honest_rate|content_vis|+0.0751256|0|1.04681e-11|
|h_a|honest_rate|budget_scale|-0.134637|0|1.07009e-16|
|h_a|honest_rate|fatigue|+0.128422|0|2.78649e-16|
|h_a|honest_rate|prior_bias|+0.0368301|1.22473e-216|1.82136e-06|
|h_a|flow_value|p_am|+0.0110216|2.59837e-110|1.18452e-05|
|h_a|flow_value|bypass_meta_vis|-0.00942582|3.94263e-89|8.13876e-05|
|h_a|flow_value|audit_vis|+0.00633957|8.38005e-49|0.00360704|
|h_a|flow_value|Q|+0.0222666|2.01171e-238|1.57453e-10|
|h_a|flow_value|skew_dir|-0.0146168|6.86772e-156|2.04383e-07|
|h_a|flow_value|peer_crowd_coef|-0.013178|3.97651e-138|9.83927e-07|
|h_a|flow_value|content_vis|+0.0359825|0|1.60366e-14|
|h_a|cvar_u_merit_promo|M_src_attr|-0.0144919|5.43196e-166|6.82602e-06|
|h_a|cvar_u_merit_promo|Q|+0.0177458|7.9618e-205|3.69016e-07|
|h_a|cvar_u_merit_promo|skew_dir|-0.00951323|9.23122e-99|0.000830795|
|h_a|cvar_u_merit_promo|content_vis|-0.079828|0|1.69183e-19|
|h_a|cvar_u_merit_promo|prior_bias|+0.0163036|3.65042e-188|1.30748e-06|
|h_a|cvar_u_res|p_am|+0.015552|2.83228e-140|3.72288e-08|
|h_a|cvar_u_res|bypass_meta_vis|+0.00741412|4.18789e-49|0.000641601|
|h_a|cvar_u_res|M_src_attr|+0.0165848|3.18958e-151|1.27927e-08|
|h_a|cvar_u_res|peer_crowd_coef|+0.0374673|0|2.95257e-15|
|h_a|cvar_u_res|budget_scale|+0.364173|0|8.81353e-36|
|h_a|cvar_u_res|fatigue|-0.0699948|0|8.41371e-21|
|h_a|cvar_u_res|prior_bias|+0.0121347|2.80852e-102|1.71208e-06|
|h_a|cvar_u_trust|hysteresis_asym|-0.0519092|0|2.91005e-12|
|h_a|cvar_u_trust|content_vis|-0.021235|0|8.77345e-06|
|h_a|cvar_u_trust|budget_scale|-0.0219864|0|5.49162e-06|
|h_a|cvar_u_trust|fatigue|+0.0216769|0|6.65671e-06|
|h_a|cvar_u_trust|mid_retaliation|-0.0121469|1.17843e-228|0.00315829|
|h_a|cvar_u_escalation|audit_vis|+0.0130844|6.88663e-171|0.000106154|
|h_a|cvar_u_escalation|M_src_attr|-0.0114649|2.70618e-147|0.000433002|
|h_a|cvar_u_escalation|skew_dir|+0.0146645|1.32889e-192|2.73943e-05|
|h_a|cvar_u_escalation|peer_crowd_coef|-0.0494195|0|3.13939e-14|
|h_a|cvar_u_escalation|content_vis|-0.0437265|0|3.46609e-13|
|h_a|cvar_u_escalation|budget_scale|+0.0354503|0|1.91611e-11|
|h_a|cvar_u_escalation|fatigue|-0.0169374|1.39195e-221|4.11961e-06|
|h_b|u_merit_promo|mid_kernel|-0.0376483|3.12522e-36|6.71029e-05|
|h_b|u_res|mid_kernel|-0.00532968|6.49197e-07|0.00352477|
|h_b|u_res|delta_forget|+0.00483728|6.3356e-06|0.0053295|
|h_b|u_trust|mid_kernel|+0.00927641|1.29519e-31|0.000218557|
|h_b|u_escalation|mid_kernel|+0.0595566|5.3528e-73|4.22595e-07|
|h_b|u_conceal|mid_kernel|-0.00897796|1.24697e-07|0.00121573|
|h_b|u_conceal|audit_motive|-0.0316689|3.53685e-44|2.75934e-06|
|h_b|u_conceal|delta_forget|-0.00702146|3.60699e-05|0.00362323|
|h_b|simultaneous_collision_rate|mid_kernel|+0.0182357|1.5747e-60|2.27125e-06|
|h_b|policy_entropy_mean|mid_kernel|+0.206262|5.73283e-173|6.00594e-10|
|h_b|policy_entropy_mean|audit_motive|-0.568776|5.39504e-236|3.76895e-12|
|h_b|policy_entropy_mean|delta_forget|+0.0236932|1.87004e-46|2.85654e-05|
|h_b|fuse_trigger_rate|mid_kernel|-0.057237|1.35329e-33|0.000167925|
|h_b|lock_rate|mid_kernel|-0.0542144|1.72275e-165|2.18084e-09|
|h_b|full_content|mid_kernel|-0.105436|1.64156e-131|2.13057e-07|
|h_b|full_content|delta_forget|-0.0113842|1.31729e-18|0.00853641|
|h_b|wrong_source|mid_kernel|-0.00526158|1.446e-130|1.40095e-07|
|h_b|wrong_source|delta_forget|-0.00057106|2.56971e-18|0.00591579|
|h_b|honest_rate|mid_kernel|-0.0586118|3.65832e-64|3.30184e-06|
|h_b|honest_rate|audit_motive|+0.0299059|2.93341e-32|8.99761e-05|
|h_b|honest_rate|delta_forget|+0.0147762|6.55649e-12|0.0024218|
|h_b|flow_value|mid_kernel|-0.0383047|1.26086e-47|5.91e-05|
|h_b|cvar_u_merit_promo|mid_kernel|-0.0208173|1.09589e-15|0.000924721|
|h_b|cvar_u_res|audit_motive|-0.00488609|0.00027876|0.00954454|
|h_b|cvar_u_trust|mid_kernel|+0.0193369|2.62643e-64|6.98647e-06|
|h_b|cvar_u_escalation|mid_kernel|+0.0401982|2.13095e-71|1.8582e-06|
|h_c|u_res|a4_on|-0.0353723|1.28991e-70|0.000388113|
|h_c|u_res|budget_scale|+0.314974|7.42475e-203|8.0095e-09|
|h_c|u_res|fatigue|-0.0604895|2.30112e-101|2.91882e-05|
|h_c|u_trust|budget_scale|-0.0118856|3.18202e-55|0.000131059|
|h_c|u_trust|fatigue|+0.0142791|6.86254e-65|5.38789e-05|
|h_c|u_escalation|a4_on|-0.0178083|1.26811e-19|0.000950856|
|h_c|u_escalation|budget_scale|+0.0493239|1.45116e-62|7.0047e-06|
|h_c|u_escalation|fatigue|-0.0192736|6.47444e-22|0.000659657|
|h_c|u_conceal|a4_on|-0.0292267|1.82826e-50|2.46956e-05|
|h_c|u_conceal|budget_scale|+0.11052|4.6386e-126|3.33886e-08|
|h_c|u_conceal|fatigue|-0.106255|9.05203e-124|4.0638e-08|
|h_c|simultaneous_collision_rate|a4_on|+0.0113316|1.20609e-34|0.000750774|
|h_c|simultaneous_collision_rate|budget_scale|+0.025342|1.03747e-74|1.56268e-05|
|h_c|simultaneous_collision_rate|fatigue|-0.00996723|1.27078e-29|0.00135208|
|h_c|miscoordination_rate|a4_on|+0.0702971|7.79525e-89|1.21975e-05|
|h_c|miscoordination_rate|budget_scale|+0.0718688|4.28005e-90|1.09377e-05|
|h_c|miscoordination_rate|fatigue|-0.0261699|2.34529e-37|0.00138092|
|h_c|policy_entropy_mean|a4_on|+0.058531|6.33967e-94|2.1791e-05|
|h_c|policy_entropy_mean|budget_scale|+0.0578968|2.45799e-93|2.29881e-05|
|h_c|policy_entropy_mean|fatigue|-0.0424236|1.49547e-75|0.000104636|
|h_c|fuse_trigger_rate|budget_scale|+0.0818074|4.33046e-61|5.01701e-05|
|h_c|fuse_trigger_rate|fatigue|-0.0947652|4.94083e-69|2.44416e-05|
|h_c|mask_rate|a4_on|-0.675228|0|1.45895e-10|
|h_c|lock_rate|budget_scale|+0.00986196|4.05813e-109|2.35725e-07|
|h_c|lock_rate|fatigue|-0.0074138|2.89639e-92|9.76244e-07|
|h_c|full_content|budget_scale|+0.0611308|1.35328e-84|1.76016e-06|
|h_c|full_content|fatigue|-0.0249017|5.31904e-38|0.000144684|
|h_c|wrong_source|budget_scale|+0.00306468|2.34459e-85|1.53967e-06|
|h_c|wrong_source|fatigue|-0.00124764|1.50454e-38|0.00012746|
|h_c|honest_rate|a4_on|+0.0374294|8.92965e-39|0.000443265|
|h_c|honest_rate|budget_scale|-0.0917369|1.61448e-85|5.69641e-06|
|h_c|honest_rate|fatigue|+0.0966401|1.56141e-88|4.40218e-06|
|h_c|flow_value|budget_scale|+0.0119855|1.12049e-14|0.00675095|
|h_c|cvar_u_res|a4_on|-0.0635466|2.24609e-108|6.5977e-05|
|h_c|cvar_u_res|budget_scale|+0.371008|2.97224e-217|1.04205e-08|
|h_c|cvar_u_res|fatigue|-0.0763844|2.14222e-119|2.68677e-05|
|h_c|cvar_u_trust|budget_scale|-0.0171218|6.37762e-70|2.37141e-06|
|h_c|cvar_u_trust|fatigue|+0.017673|1.35848e-71|2.02628e-06|
|h_c|cvar_u_escalation|a4_on|-0.0131086|1.31464e-18|0.00082932|
|h_c|cvar_u_escalation|budget_scale|+0.0356547|1.11129e-59|6.61587e-06|
|h_c|cvar_u_escalation|fatigue|-0.0136475|1.1816e-19|0.000688163|
|h_d|u_merit_promo|obs_confirm|+0.132993|5.21911e-84|1.18397e-06|
|h_d|u_merit_promo|silence_bias|-0.133524|3.31597e-84|1.16075e-06|
|h_d|u_res|obs_confirm|+0.0576216|5.87692e-95|0.000237268|
|h_d|u_trust|obs_confirm|+0.0436069|6.99477e-92|3.55714e-06|
|h_d|u_trust|silence_bias|-0.0666503|3.97736e-117|4.31815e-07|
|h_d|u_escalation|rho_vis|+0.0111377|1.20319e-09|0.00243344|
|h_d|u_escalation|obs_confirm|-0.0234844|2.83316e-28|7.41634e-05|
|h_d|u_conceal|rho_vis|+0.0222616|1.14471e-31|0.00329286|
|h_d|u_conceal|obs_confirm|+0.0189708|7.47334e-26|0.00649261|
|h_d|u_conceal|silence_bias|-0.0341141|1.30128e-50|0.000474846|
|h_d|simultaneous_collision_rate|obs_confirm|-0.0274892|1.11542e-72|0.00444075|
|h_d|miscoordination_rate|obs_confirm|+0.0809104|4.82309e-75|2.72912e-06|
|h_d|miscoordination_rate|silence_bias|-0.0600672|8.13374e-59|1.19109e-05|
|h_d|policy_entropy_mean|obs_confirm|+0.0672227|8.55815e-78|0.000597809|
|h_d|policy_entropy_mean|silence_bias|+0.0420433|1.55167e-52|0.00487841|
|h_d|fuse_trigger_rate|obs_confirm|-0.18602|1.88658e-84|5.322e-06|
|h_d|fuse_trigger_rate|silence_bias|+0.326926|1.18056e-117|3.22985e-07|
|h_d|lock_rate|obs_confirm|+0.0113667|7.02417e-74|5.24343e-07|
|h_d|lock_rate|silence_bias|+0.011001|4.3201e-72|6.17062e-07|
|h_d|full_content|obs_confirm|+0.322308|1.60878e-160|6.80464e-09|
|h_d|full_content|silence_bias|+0.100302|6.73379e-90|2.293e-06|
|h_d|wrong_source|obs_confirm|+0.0161233|3.02478e-161|6.32494e-09|
|h_d|wrong_source|silence_bias|+0.00501267|9.07052e-91|2.14271e-06|
|h_d|honest_rate|rho_vis|-0.0291765|5.53472e-36|0.00140395|
|h_d|honest_rate|obs_confirm|-0.0433463|1.99918e-54|0.000221511|
|h_d|honest_rate|silence_bias|+0.0205545|3.80516e-23|0.0064472|
|h_d|flow_value|obs_confirm|+0.142382|3.60873e-102|1.13683e-06|
|h_d|flow_value|silence_bias|-0.139156|7.15994e-101|1.27406e-06|
|h_d|cvar_u_merit_promo|obs_confirm|+0.0857482|1.27529e-61|8.53523e-07|
|h_d|cvar_u_merit_promo|silence_bias|-0.160238|6.43633e-97|3.77875e-08|
|h_d|cvar_u_res|obs_confirm|+0.0678915|5.20774e-95|0.000845472|
|h_d|cvar_u_trust|obs_confirm|+0.0307396|5.39352e-74|8.41994e-06|
|h_d|cvar_u_trust|silence_bias|-0.077883|7.39842e-129|8.27812e-08|
|h_d|cvar_u_escalation|rho_vis|+0.00808607|5.33009e-10|0.00504319|
|h_d|cvar_u_escalation|obs_confirm|-0.0170269|5.0768e-29|0.000168446|
|h_f|u_merit_promo|layer_error|+0.0107026|3.47485e-28|9.54859e-06|
|h_f|u_res|missing_denominator|-0.0180178|2.05479e-28|5.89658e-05|
|h_f|u_res|layer_error|-0.0165573|1.5487e-25|8.88863e-05|
|h_f|u_conceal|layer_error|+0.017337|6.78601e-16|0.000895143|
|h_f|simultaneous_collision_rate|missing_denominator|+0.00668135|4.15968e-09|0.00246574|
|h_f|policy_entropy_mean|missing_denominator|-0.00696853|0.00369167|0.00676449|
|h_f|lock_rate|layer_error|+0.00221331|5.82347e-21|1.81231e-05|
|h_f|full_content|layer_error|+0.0339999|5.28049e-31|7.97386e-05|
|h_f|wrong_source|layer_error|+0.00170104|8.0514e-31|5.63404e-05|
|h_f|flow_value|layer_error|+0.0116105|1.2313e-29|2.00842e-06|
|h_f|cvar_u_merit_promo|layer_error|+0.00326548|8.70146e-12|0.00393421|
|h_f|cvar_u_res|missing_denominator|-0.0227923|4.65212e-31|9.3926e-05|
|h_f|cvar_u_res|layer_error|-0.0178376|3.78037e-23|0.000304206|
|h_f|cvar_u_trust|layer_error|-0.00251128|2.11127e-07|0.00047827|
|h_i|u_merit_promo|content_vis|+0.0625846|7.13727e-94|6.47886e-07|
|h_i|u_res|content_vis|+0.019715|3.44149e-57|0.0036495|
|h_i|u_trust|content_vis|+0.0189194|4.30813e-84|0.00477225|
|h_i|u_escalation|bypass_meta_vis|-0.00646633|4.38963e-07|0.001798|
|h_i|u_escalation|content_vis|-0.0364828|3.02546e-64|4.1075e-07|
|h_i|u_escalation|mid_retaliation|-0.0104106|1.35389e-14|0.00019615|
|h_i|u_conceal|content_vis|-0.133001|8.4907e-130|6.51288e-09|
|h_i|u_conceal|fuse_penalty|-0.0221773|3.49789e-32|4.7559e-05|
|h_i|simultaneous_collision_rate|bypass_meta_vis|-0.00319656|2.5981e-08|0.00775704|
|h_i|simultaneous_collision_rate|mid_retaliation|-0.00454305|3.62039e-14|0.0017102|
|h_i|miscoordination_rate|content_vis|+0.0807993|3.02053e-13|3.05417e-06|
|h_i|miscoordination_rate|mid_retaliation|+0.0358016|0.000690432|0.000164672|
|h_i|policy_entropy_mean|bypass_meta_vis|+0.01723|2.54068e-11|0.00200729|
|h_i|policy_entropy_mean|content_vis|+0.397372|1.0157e-166|4.10604e-10|
|h_i|policy_entropy_mean|mid_retaliation|+0.0283406|2.74163e-23|0.000199183|
|h_i|fuse_trigger_rate|content_vis|-0.120396|4.15862e-73|0.000130391|
|h_i|fuse_trigger_rate|fuse_penalty|-0.0718088|4.69393e-46|0.00147174|
|h_i|mask_rate|bypass_meta_vis|+0.00476713|2.00894e-91|7.88615e-07|
|h_i|mask_rate|content_vis|+0.00862536|4.36924e-127|4.10084e-08|
|h_i|mask_rate|mid_retaliation|+0.0114686|1.48789e-144|9.88344e-09|
|h_i|lock_rate|bypass_meta_vis|+0.00736412|9.74762e-105|1.85331e-08|
|h_i|lock_rate|content_vis|-0.572365|0|6.55157e-18|
|h_i|contact_only|bypass_meta_vis|+0.0845024|5.73198e-234|1.81086e-14|
|h_i|contact_only|content_vis|-0.104398|5.22512e-247|6.29179e-15|
|h_i|contact_only|mid_retaliation|-0.00225908|1.2742e-26|1.30681e-06|
|h_i|full_content|bypass_meta_vis|-0.0109246|2.08031e-21|0.00310563|
|h_i|full_content|content_vis|+0.357377|1.29047e-215|1.17344e-10|
|h_i|wrong_source|bypass_meta_vis|-0.000546205|1.68255e-22|0.00306293|
|h_i|wrong_source|content_vis|+0.0178528|9.62099e-218|1.1599e-10|
|h_i|honest_rate|content_vis|+0.0975907|1.11171e-101|1.53252e-07|
|h_i|honest_rate|fuse_penalty|+0.0164882|1.3503e-17|0.000909909|
|h_i|flow_value|content_vis|+0.0671006|1.19485e-111|5.5287e-07|
|h_i|cvar_u_merit_promo|content_vis|-0.0583797|3.09615e-92|4.16632e-08|
|h_i|cvar_u_res|content_vis|-0.0112059|1.04722e-23|0.00149382|
|h_i|cvar_u_escalation|bypass_meta_vis|-0.00421958|2.57717e-05|0.00761144|
|h_i|cvar_u_escalation|content_vis|-0.025584|3.59476e-57|1.52571e-06|
|h_i|cvar_u_escalation|mid_retaliation|-0.00709226|1.46263e-11|0.000778953|

## 完整性

历史 75 个文件的 SHA-256 与时间戳核验 True。清单及分套核验 True。pytest 32 passed, 2 subtests passed in 118.02s (0:01:58)。

[检查点](overnight_checkpoint.json) · [基准清单](megumi_n8_t8_ext/audit_manifest.json) · [科层清单](bureaucracy_n8_t16/audit_manifest.json) · [回归日志](megumi_n8_t8_ext/regression/CP-3/full/audit.log)
