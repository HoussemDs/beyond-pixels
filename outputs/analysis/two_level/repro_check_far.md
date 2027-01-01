# Reproduction check, far adjustment (scripts/xai_far_confound.py, B = 500, rng 23)

- OK  E only / C1 far biased - far control: mine +0.447 [+0.281, +0.597], published +0.447 [+0.281, +0.597]
- OK  E only / C2 near biased - near control: mine -0.109 [-0.169, -0.062], published -0.109 [-0.169, -0.062]
- OK  E only / C3 DiD: mine +0.556 [+0.373, +0.717], published +0.556 [+0.373, +0.717]
- OK  E only / C4 control far - near: mine -0.773 [-0.895, -0.565], published -0.773 [-0.895, -0.565]
- OK  E_in only / C1 far biased - far control: mine +0.138 [-0.000, +0.278], published +0.138 [-0.000, +0.278]
- OK  E_in only / C2 near biased - near control: mine -0.133 [-0.206, -0.076], published -0.133 [-0.206, -0.076]
- OK  E_in only / C3 DiD: mine +0.271 [+0.120, +0.440], published +0.271 [+0.120, +0.440]
- OK  E_in only / C4 control far - near: mine -0.670 [-0.816, -0.418], published -0.670 [-0.816, -0.418]
- OK  E_in + E_out / C1 far biased - far control: mine +0.440 [+0.288, +0.588], published +0.440 [+0.288, +0.588]
- OK  E_in + E_out / C2 near biased - near control: mine -0.120 [-0.191, -0.067], published -0.120 [-0.191, -0.067]
- OK  E_in + E_out / C3 DiD: mine +0.560 [+0.411, +0.713], published +0.560 [+0.411, +0.713]
- OK  E_in + E_out / C4 control far - near: mine -0.748 [-0.870, -0.521], published -0.748 [-0.870, -0.521]
- OK  E_in + E_out + label + anatomy + disease effect / C1 far biased - far control: mine +0.409 [+0.249, +0.566], published +0.409 [+0.249, +0.566]
- OK  E_in + E_out + label + anatomy + disease effect / C2 near biased - near control: mine -0.060 [-0.165, +0.051], published -0.060 [-0.165, +0.051]
- OK  E_in + E_out + label + anatomy + disease effect / C3 DiD: mine +0.469 [+0.299, +0.632], published +0.469 [+0.299, +0.632]
- OK  E_in + E_out + label + anatomy + disease effect / C4 control far - near: mine -0.402 [-0.561, -0.239], published -0.402 [-0.561, -0.239]

## xai_far_assoc.py (rng 19, B = 1000)
- OK  partial rho (E) / C1 far biased - far control: mine +0.447 [+0.256, +0.607], published +0.447 [+0.256, +0.607]
- OK  partial rho (E) / C2 near biased - near control: mine -0.109 [-0.176, -0.063], published -0.109 [-0.176, -0.063]
- OK  partial rho (E) / C3 DiD (C1 - C2): mine +0.556 [+0.371, +0.723], published +0.556 [+0.371, +0.723]
- OK  partial rho (E) / C4 control far - control near: mine -0.773 [-0.898, -0.541], published -0.773 [-0.898, -0.541]
- OK  partial rho (E+label+S+D) / C1 far biased - far control: mine +0.423 [+0.260, +0.562], published +0.423 [+0.260, +0.562]
- OK  partial rho (E+label+S+D) / C2 near biased - near control: mine -0.081 [-0.184, +0.042], published -0.081 [-0.184, +0.042]
- OK  partial rho (E+label+S+D) / C3 DiD (C1 - C2): mine +0.505 [+0.321, +0.661], published +0.505 [+0.321, +0.661]
- OK  partial rho (E+label+S+D) / C4 control far - control near: mine -0.441 [-0.613, -0.257], published -0.441 [-0.613, -0.257]

RESULT: ALL CHECKS PASS
common bias subjects n = 248, B = 2000
