import re
out=open('results/prof-widths.txt').read()
prof={}
for blk in re.split(r"=== Serialized Stage Breakdown \(T=",out)[1:]:
    T=int(blk.split(",")[0]); d={}
    for m in re.finditer(r"^\s+(\d\w+)\s+([\d.]+) us",blk,re.M): d[m.group(1)]=float(m.group(2))
    prof[T]=d
# mode1 graphed gpu us, rounds, tok/round ; mode2 non-layer phases
m1={2:(3079,2850.8,2856.7,1.459),3:(2144,3101.7,3107.9,1.968),4:(2797,3339.9,3346.3,2.436),8:(2717,4520.1,4527.1,4.959)}
ph={2:dict(misc=3.7+5.6+9.3+0.4+3.7,head=132.5,ctx=46.3,draft=464.3),
    3:dict(misc=3.8+5.6+9.4+0.4+3.7,head=135.3,ctx=51.6,draft=466.3),
    4:dict(misc=3.8+5.7+9.4+0.4+3.7,head=138.2,ctx=48.1,draft=472.7),
    8:dict(misc=3.8+5.7+13.3+0.4+3.7,head=149.7,ctx=63.0,draft=488.7)}
groups={ # verify-forward components (serialized profile stage names)
 'GR mixers (gr_down/up, attn+mlp)':['03a_attn_gr_down_x40','03b_attn_gr_up_x40','10a_mlp_gr_down_x40','10b_mlp_gr_up_x40'],
 'GDN attention (30 layers)':['04a_gdn_qkvz_x30','04b_gdn_ab_x30','05_gdn_conv_rec_norm_x30','05b_gdn_outproj_x30'],
 'QSA attention (10 layers, incl. indexer)':['06_qsa_qkv_idx_x10','07_qsa_rope_kv_idxprep_x10','08a1_idx_score_x10','08a2_idx_select_x10','08a3_ram_gather_x10','08b_qsa_attn_x10','09_qsa_oproj_x10'],
 'MoE router+route':['11a_router_gemv_x40','11b_moe_route_x40'],
 'MoE shared expert':['12_moe_shared_x40'],
 'MoE experts up':['13_moe_up_x40'],
 'MoE experts down':['14_moe_down_x40'],
 'embed+PLE':['01_embed','02_ple_L1'],
}
res={}
for T in (2,3,4,8):
    n,gpu,wall,tok=m1[T]; p=ph[T]; d=prof[T]
    nonlayer=sum(p.values())
    layers=gpu-nonlayer
    ser={g:sum(d[k] for k in ks) for g,ks in groups.items()}
    S=sum(ser.values()); f=layers/S
    row={g:v*f for g,v in ser.items()}
    # draft split: scale profile df stages to measured ctx/draft
    dser={'draft fwd (conv/qkv/swa/oproj/mlp)':d['20_df_embed']+d['21_df_conv_prep_x10']+d['22_df_qkv_rope_x5']+d['23_df_swa_attn_x5']+d['24_df_oproj_fin_x5']+d['25_df_mlp_x5'],
          'draft head (32k FP8)':d['26_df_head_x7'],'draft topk16+selector':d['27_df_topk16_sel']}
    dsum=sum(dser.values())
    for g,v in dser.items(): row[g]=v*p['draft']/dsum
    row['draft ctx materialize']=p['ctx']
    row['lm_head (screened, sampled) + accept + fold launch']=p['head']
    row['mixer, in/out copies, embed, join']=p['misc']
    row['host: pre-launch + launch/sync + post + between rounds']=wall-gpu+0.1+1.2
    res[T]=(n,wall,tok,row,layers,S,f)
N=sum(v[0] for v in res.values())
keys=list(res[8][3].keys())
print("| component | T=2 us | T=3 us | T=4 us | T=8 us | mix-weighted us | % of round |")
mix={k:sum(res[T][0]*res[T][3][k] for T in res)/N for k in keys}
W=sum(res[T][0]*res[T][1] for T in res)/N
for k in keys:
    print(f"| {k} | "+" | ".join(f"{res[T][3][k]:.0f}" for T in (2,3,4,8))+f" | {mix[k]:.0f} | {100*mix[k]/W:.1f}% |")
print("| ROUND wall (measured) | "+" | ".join(f"{res[T][1]:.0f}" for T in (2,3,4,8))+f" | {W:.0f} | 100% |")
print("| tokens/round (measured) | "+" | ".join(f"{res[T][2]:.3f}" for T in (2,3,4,8))+" | | |")
print("| tok/s of that width | "+" | ".join(f"{res[T][2]/res[T][1]*1e6:.0f}" for T in (2,3,4,8))+" | | |")
for T in res: print(T,"layers graph",round(res[T][4]),"serialized layer sum",round(res[T][5]),"scale",round(res[T][6],3))
print("sum check", sum(mix.values()), W)
