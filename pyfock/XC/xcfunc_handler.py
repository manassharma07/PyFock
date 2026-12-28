from pyfock.XC import lda_x, lda_x_cupy, lda_c_vwn, lda_c_vwn_cupy, lda_c_pw, lda_c_pw_cupy, lda_c_pw_mod, lda_c_pw_mod_cupy
from pyfock.XC import lda_c_pz, lda_c_pz_cupy, lda_c_pz_mod, lda_c_pz_mod_cupy
from pyfock.XC import lda_c_vwn_rpa, lda_c_vwn_rpa_cupy
from pyfock.XC import gga_x_pbe, gga_x_pbe_cupy, gga_c_pbe, gga_c_pbe_cupy, gga_x_b88, gga_x_b88_cupy, gga_c_lyp, gga_c_lyp_cupy
from pyfock.XC import gga_x_pbe_sol, gga_x_pbe_sol_cupy, gga_c_pbe_sol, gga_c_pbe_sol_cupy
from pyfock.XC import gga_x_rpbe, gga_x_rpbe_cupy
from pyfock.XC import gga_x_pw91, gga_x_pw91_cupy, gga_c_pw91, gga_c_pw91_cupy
from pyfock.XC import gga_c_p86, gga_c_p86_cupy
from pyfock.XC import mgga_x_tpss, mgga_x_tpss_cupy, mgga_c_tpss, mgga_c_tpss_cupy
from pyfock.XC import mgga_x_m06_l, mgga_x_m06_l_cupy, mgga_c_m06_l, mgga_c_m06_l_cupy
from pyfock.XC import mgga_x_r2scan, mgga_x_r2scan_cupy, mgga_c_r2scan, mgga_c_r2scan_cupy
from pyfock.XC import mgga_x_task, mgga_x_task_cupy
from pyfock.XC.pointwise import POINTWISE_GGA_IDS, SR_B88_033, eval_pointwise_arrays

# LibXC IDs of implemented functionals
# 1   - LDA_X
# 7   - LDA_C_VWN
# 9   - LDA_C_PZ
# 10  - LDA_C_PZ_MOD
# 12  - LDA_C_PW
# 13  - LDA_C_PW_MOD
# 101 - GGA_X_PBE
# 106 - GGA_X_B88
# 109 - GGA_X_PW91
# 116 - GGA_X_PBE_SOL
# 117 - GGA_X_RPBE
# 130 - GGA_C_PBE
# 131 - GGA_C_LYP
# 132 - GGA_C_P86
# 133 - GGA_C_PBE_SOL
# 134 - GGA_C_PW91
# 202 - MGGA_X_TPSS
# 203 - MGGA_X_M06_L
# 231 - MGGA_C_TPSS
# 233 - MGGA_C_M06_L
# 497 - MGGA_X_R2SCAN
# 498 - MGGA_C_R2SCAN
# 707 - MGGA_X_TASK
# 144 - GGA_X_RPW86, 254 - MGGA_XC_B97M_V, 263 - MGGA_X_SCAN, 267 - MGGA_C_SCAN
# and the composites and (range-separated) hybrids below. IDs from 900000 on are PyFock's own: functionals
# that LibXC has no ID for.
_IMPLEMENTED_IDS = {
    1, 7, 8, 9, 10, 12, 13,
    101, 106, 109, 116, 117, 130, 131, 132, 133, 134,
    202, 203, 231, 233, 497, 498, 707,
    402, 406, 475,  # global hybrids (semilocal part from the components below, exact exchange via RI-K)
    264, 396, 457, 659, 660, 661,                    # global hybrid meta-GGAs
    144, 254, 263, 267, 255, 292, 584,               # rPW86, B97M-V, SCAN, VV10, SCAN + rVV10 / VV10
    399, 400, 433, 463, 464, 466, 471, 531,          # range-separated hybrids
    900254, 900255, 900466, 900498, 900531, SR_B88_033,
}


# ──────────────────────────────────────────────────────────────────────────────
# Metadata tables
# ──────────────────────────────────────────────────────────────────────────────

# Add to _FUNCTIONAL_DATA or as a separate mapping
_FUNCTIONAL_FAMILY = {
    1:   1,  # LDA_X        → LDA
    7:   1,  # LDA_C_VWN    → LDA
    8:   1,  # LDA_C_VWN_RPA → LDA
    9:   1,  # LDA_C_PZ     → LDA
    10:  1,  # LDA_C_PZ_MOD → LDA
    12:  1,  # LDA_C_PW     → LDA
    13:  1,  # LDA_C_PW_MOD → LDA
    101: 2,  # GGA_X_PBE    → GGA
    106: 2,  # GGA_X_B88    → GGA
    109: 2,  # GGA_X_PW91   → GGA
    116: 2,  # GGA_X_PBE_SOL→ GGA
    117: 2,  # GGA_X_RPBE   → GGA
    130: 2,  # GGA_C_PBE    → GGA
    131: 2,  # GGA_C_LYP    → GGA
    132: 2,  # GGA_C_P86    → GGA
    133: 2,  # GGA_C_PBE_SOL→ GGA
    134: 2,  # GGA_C_PW91   → GGA
    74:  4,  # MGGA_C_MN12_L   → MGGA
    75:  4,  # MGGA_C_M11_L    → MGGA
    202: 4,  # MGGA_X_TPSS     → MGGA
    203: 4,  # MGGA_X_M06_L    → MGGA
    212: 4,  # MGGA_X_REVTPSS  → MGGA
    226: 4,  # MGGA_X_M11_L    → MGGA
    227: 4,  # MGGA_X_MN12_L   → MGGA
    231: 4,  # MGGA_C_TPSS     → MGGA
    233: 4,  # MGGA_C_M06_L    → MGGA
    241: 4,  # MGGA_C_REVTPSS  → MGGA
    497: 4,  # MGGA_X_R2SCAN   → MGGA
    498: 4,  # MGGA_C_R2SCAN   → MGGA
    642: 4,  # MGGA_C_R2SCAN01 → MGGA
    645: 4,  # MGGA_X_R2SCAN01 → MGGA
    700: 4,  # MGGA_X_SCANL    → MGGA
    702: 4,  # MGGA_C_SCANL    → MGGA
    707: 4,  # MGGA_X_TASK     → MGGA
    718: 4,  # MGGA_X_R2SCANL  → MGGA
    719: 4,  # MGGA_C_R2SCANL  → MGGA
    402: 3,  # HYB_GGA_XC_B3LYP  → hybrid (GGA semilocal part)
    406: 3,  # HYB_GGA_XC_PBEH   → hybrid (GGA semilocal part)
    475: 3,  # HYB_GGA_XC_B3LYP5 → hybrid (GGA semilocal part)
    144: 2,  # GGA_X_RPW86        → GGA
    255: 2,  # GGA_XC_VV10        → GGA (and nonlocal correlation)
    254: 4,  # MGGA_XC_B97M_V     → MGGA (and nonlocal correlation)
    263: 4,  # MGGA_X_SCAN        → MGGA
    267: 4,  # MGGA_C_SCAN        → MGGA
    292: 4,  # MGGA_C_SCAN_RVV10  → MGGA (and nonlocal correlation)
    584: 4,  # MGGA_C_SCAN_VV10   → MGGA (and nonlocal correlation)
    SR_B88_033: 2,  # GGA_X_SR_B88 → GGA
    900254: 4,  # MGGA_XC_B97M_RV    → MGGA (and nonlocal correlation)
    900255: 2,  # GGA_XC_RVV10       → GGA (and nonlocal correlation)
    900498: 4,  # MGGA_C_R2SCAN_RVV10 → MGGA (and nonlocal correlation)
    264: 3,  # HYB_MGGA_X_SCAN0     → hybrid
    396: 3,  # HYB_MGGA_XC_TPSS0    → hybrid
    457: 3,  # HYB_MGGA_XC_TPSSH    → hybrid
    659: 3,  # HYB_MGGA_XC_R2SCANH  → hybrid
    660: 3,  # HYB_MGGA_XC_R2SCAN0  → hybrid
    661: 3,  # HYB_MGGA_XC_R2SCAN50 → hybrid
    399: 3,  # HYB_GGA_XC_WB97X_D3  → range-separated hybrid
    400: 3,  # HYB_GGA_XC_LC_BLYP   → range-separated hybrid
    433: 3,  # HYB_GGA_XC_CAM_B3LYP → range-separated hybrid
    463: 3,  # HYB_GGA_XC_WB97      → range-separated hybrid
    464: 3,  # HYB_GGA_XC_WB97X     → range-separated hybrid
    466: 3,  # HYB_GGA_XC_WB97X_V   → range-separated hybrid (and nonlocal correlation)
    471: 3,  # HYB_GGA_XC_WB97X_D   → range-separated hybrid
    531: 3,  # HYB_MGGA_XC_WB97M_V  → range-separated hybrid (and nonlocal correlation)
    900466: 3,  # HYB_GGA_XC_WB97X_RV  → range-separated hybrid (and nonlocal correlation)
    900531: 3,  # HYB_MGGA_XC_WB97M_RV → range-separated hybrid (and nonlocal correlation)
}

# Family of the semilocal part of the hybrids that are evaluated by one kernel rather than from components
_SEMILOCAL_KERNEL_FAMILY = {399: 2, 463: 2, 464: 2, 466: 2, 471: 2, 531: 4}

FAMILY_LDA    = 1
FAMILY_GGA    = 2
FAMILY_HYBRID = 3
FAMILY_MGGA   = 4

# Maps LibXC ID → (canonical name, citation)
_FUNCTIONAL_DATA = {
    1: (
        "LDA_X",
        "P. A. M. Dirac, Math. Proc. Cambridge Philos. Soc. 26, 376 (1930); "
        "F. Bloch, Z. Phys. 57, 545 (1929).",
    ),
    7: (
        "LDA_C_VWN",
        "S. H. Vosko, L. Wilk, and M. Nusair, Can. J. Phys. 58, 1200 (1980).",
    ),
    8: (
        "LDA_C_VWN_RPA",
        "S. H. Vosko, L. Wilk, and M. Nusair, Can. J. Phys. 58, 1200 (1980) [RPA parametrization].",
    ),
    9: (
        "LDA_C_PZ",
        "J. P. Perdew and A. Zunger, Phys. Rev. B 23, 5048 (1981).",
    ),
    10: (
        "LDA_C_PZ_MOD",
        "J. P. Perdew and A. Zunger, Phys. Rev. B 23, 5048 (1981) [modified parameterisation].",
    ),
    12: (
        "LDA_C_PW",
        "J. P. Perdew and Y. Wang, Phys. Rev. B 45, 13244 (1992).",
    ),
    13: (
        "LDA_C_PW_MOD",
        "J. P. Perdew and Y. Wang, Phys. Rev. B 45, 13244 (1992) [modified parameterisation].",
    ),
    101: (
        "GGA_X_PBE",
        "J. P. Perdew, K. Burke, and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996).",
    ),
    106: (
        "GGA_X_B88",
        "A. D. Becke, Phys. Rev. A 38, 3098 (1988).",
    ),
    109: (
        "GGA_X_PW91",
        "J. P. Perdew, in Electronic Structure of Solids '91, edited by P. Ziesche and H. Eschrig "
        "(Akademie Verlag, Berlin, 1991); "
        "J. P. Perdew, J. A. Chevary, S. H. Vosko, K. A. Jackson, M. R. Pederson, D. J. Singh, "
        "and C. Fiolhais, Phys. Rev. B 46, 6671 (1992).",
    ),
    116: (
        "GGA_X_PBE_SOL",
        "J. P. Perdew, A. Ruzsinszky, G. I. Csonka, O. A. Vydrov, G. E. Scuseria, "
        "L. A. Constantin, X. Zhou, and K. Burke, Phys. Rev. Lett. 100, 136406 (2008).",
    ),
    117: (
        "GGA_X_RPBE",
        "B. Hammer, L. B. Hansen, and J. K. Nørskov, Phys. Rev. B 59, 7413 (1999).",
    ),
    130: (
        "GGA_C_PBE",
        "J. P. Perdew, K. Burke, and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996).",
    ),
    131: (
        "GGA_C_LYP",
        "C. Lee, W. Yang, and R. G. Parr, Phys. Rev. B 37, 785 (1988); "
        # "B. Miehlich, A. Savin, H. Stoll, and H. Preuss, Chem. Phys. Lett. 157, 200 (1989).",
    ),
    132: (
        "GGA_C_P86",
        "J. P. Perdew, Phys. Rev. B 33, 8822 (1986).",
    ),
    133: (
        "GGA_C_PBE_SOL",
        "J. P. Perdew, A. Ruzsinszky, G. I. Csonka, O. A. Vydrov, G. E. Scuseria, "
        "L. A. Constantin, X. Zhou, and K. Burke, Phys. Rev. Lett. 100, 136406 (2008).",
    ),
    134: (
        "GGA_C_PW91",
        "J. P. Perdew, J. A. Chevary, S. H. Vosko, K. A. Jackson, M. R. Pederson, D. J. Singh, "
        "and C. Fiolhais, Phys. Rev. B 46, 6671 (1992).",
    ),
    74: (
        "MGGA_C_MN12_L",
        "R. Peverati and D. G. Truhlar, Phys. Chem. Chem. Phys. 14, 16187 (2012).",
    ),
    75: (
        "MGGA_C_M11_L",
        "R. Peverati and D. G. Truhlar, J. Phys. Chem. Lett. 3, 117 (2012).",
    ),
    202: (
        "MGGA_X_TPSS",
        "J. Tao, J. P. Perdew, V. N. Staroverov, and G. E. Scuseria, "
        "Phys. Rev. Lett. 91, 146401 (2003); "
        "J. P. Perdew, J. Tao, V. N. Staroverov, and G. E. Scuseria, "
        "J. Chem. Phys. 120, 6898 (2004).",
    ),
    203: (
        "MGGA_X_M06_L",
        "Y. Zhao and D. G. Truhlar, J. Chem. Phys. 125, 194101 (2006).",
    ),
    212: (
        "MGGA_X_REVTPSS",
        "J. P. Perdew, A. Ruzsinszky, G. I. Csonka, L. A. Constantin, and J. Sun, Phys. Rev. Lett. 103, 026403 (2009).",
    ),
    226: (
        "MGGA_X_M11_L",
        "R. Peverati and D. G. Truhlar, J. Phys. Chem. Lett. 3, 117 (2012).",
    ),
    227: (
        "MGGA_X_MN12_L",
        "R. Peverati and D. G. Truhlar, Phys. Chem. Chem. Phys. 14, 16187 (2012).",
    ),
    231: (
        "MGGA_C_TPSS",
        "J. Tao, J. P. Perdew, V. N. Staroverov, and G. E. Scuseria, "
        "Phys. Rev. Lett. 91, 146401 (2003); "
        "J. P. Perdew, J. Tao, V. N. Staroverov, and G. E. Scuseria, "
        "J. Chem. Phys. 120, 6898 (2004).",
    ),
    233: (
        "MGGA_C_M06_L",
        "Y. Zhao and D. G. Truhlar, J. Chem. Phys. 125, 194101 (2006).",
    ),
    241: (
        "MGGA_C_REVTPSS",
        "J. P. Perdew, A. Ruzsinszky, G. I. Csonka, L. A. Constantin, and J. Sun, Phys. Rev. Lett. 103, 026403 (2009).",
    ),
    497: (
        "MGGA_X_R2SCAN",
        "J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew, and J. Sun, J. Phys. Chem. Lett. 11, 8208 (2020).",
    ),
    498: (
        "MGGA_C_R2SCAN",
        "J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew, and J. Sun, J. Phys. Chem. Lett. 11, 8208 (2020).",
    ),
    642: (
        "MGGA_C_R2SCAN01",
        "P. Bartok and J. R. Yates, J. Chem. Phys. 150, 161101 (2019).",
    ),
    645: (
        "MGGA_X_R2SCAN01",
        "P. Bartok and J. R. Yates, J. Chem. Phys. 150, 161101 (2019).",
    ),
    700: (
        "MGGA_X_SCANL",
        "A. Mejia-Rodriguez and S. B. Trickey, Phys. Rev. A 96, 052512 (2017).",
    ),
    702: (
        "MGGA_C_SCANL",
        "A. Mejia-Rodriguez and S. B. Trickey, Phys. Rev. A 96, 052512 (2017).",
    ),
    707: (
        "MGGA_X_TASK",
        "T. Aschebrock and S. Kümmel, Phys. Rev. Res. 1, 033082 (2019).",
    ),
    718: (
        "MGGA_X_R2SCANL",
        "A. P. Bartok and J. R. Yates, J. Chem. Phys. 150, 161101 (2019).",
    ),
    719: (
        "MGGA_C_R2SCANL",
        "A. P. Bartok and J. R. Yates, J. Chem. Phys. 150, 161101 (2019).",
    ),
    402: (
        "HYB_GGA_XC_B3LYP",
        "A. D. Becke, J. Chem. Phys. 98, 5648 (1993); P. J. Stephens, F. J. Devlin, C. F. Chabalowski, "
        "and M. J. Frisch, J. Phys. Chem. 98, 11623 (1994) [VWN-RPA correlation, as in LibXC and PySCF].",
    ),
    406: (
        "HYB_GGA_XC_PBEH",
        "C. Adamo and V. Barone, J. Chem. Phys. 110, 6158 (1999); "
        "M. Ernzerhof and G. E. Scuseria, J. Chem. Phys. 110, 5029 (1999).",
    ),
    475: (
        "HYB_GGA_XC_B3LYP5",
        "A. D. Becke, J. Chem. Phys. 98, 5648 (1993); P. J. Stephens, F. J. Devlin, C. F. Chabalowski, "
        "and M. J. Frisch, J. Phys. Chem. 98, 11623 (1994) [VWN5 correlation].",
    ),
    144: (
        "GGA_X_RPW86",
        "E. D. Murray, K. Lee, and D. C. Langreth, J. Chem. Theory Comput. 5, 2754 (2009).",
    ),
    255: (
        "GGA_XC_VV10",
        "O. A. Vydrov and T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010).",
    ),
    900255: (
        "GGA_XC_RVV10",
        "R. Sabatini, T. Gorni, and S. de Gironcoli, Phys. Rev. B 87, 041108(R) (2013); "
        "O. A. Vydrov and T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010).",
    ),
    SR_B88_033: (
        "GGA_X_SR_B88",
        "H. Iikura, T. Tsuneda, T. Yanai, and K. Hirao, J. Chem. Phys. 115, 3540 (2001) "
        "[short-range B88 exchange with omega = 0.33].",
    ),
    254: (
        "MGGA_XC_B97M_V",
        "N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 142, 074111 (2015).",
    ),
    900254: (
        "MGGA_XC_B97M_RV",
        "N. Mardirossian, L. Ruiz Pestana, J. C. Womack, C.-K. Skylaris, T. Head-Gordon, and M. Head-Gordon, "
        "J. Phys. Chem. Lett. 8, 35 (2017).",
    ),
    263: (
        "MGGA_X_SCAN",
        "J. Sun, A. Ruzsinszky, and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015).",
    ),
    267: (
        "MGGA_C_SCAN",
        "J. Sun, A. Ruzsinszky, and J. P. Perdew, Phys. Rev. Lett. 115, 036402 (2015).",
    ),
    292: (
        "MGGA_C_SCAN_RVV10",
        "H. Peng, Z.-H. Yang, J. P. Perdew, and J. Sun, Phys. Rev. X 6, 041005 (2016).",
    ),
    584: (
        "MGGA_C_SCAN_VV10",
        "J. G. Brandenburg, J. E. Bates, J. Sun, and J. P. Perdew, Phys. Rev. B 94, 115144 (2016).",
    ),
    900498: (
        "MGGA_C_R2SCAN_RVV10",
        "J. Ning, M. Kothakonda, J. W. Furness, A. D. Kaplan, S. Ehlert, J. G. Brandenburg, J. P. Perdew, and J. Sun, "
        "Phys. Rev. B 106, 075422 (2022).",
    ),
    264: (
        "HYB_MGGA_X_SCAN0",
        "K. Hui and J.-D. Chai, J. Chem. Phys. 144, 044114 (2016).",
    ),
    396: (
        "HYB_MGGA_XC_TPSS0",
        "S. Grimme, J. Phys. Chem. A 109, 3067 (2005).",
    ),
    457: (
        "HYB_MGGA_XC_TPSSH",
        "V. N. Staroverov, G. E. Scuseria, J. Tao, and J. P. Perdew, J. Chem. Phys. 119, 12129 (2003).",
    ),
    659: (
        "HYB_MGGA_XC_R2SCANH",
        "M. Bursch, H. Neugebauer, S. Ehlert, and S. Grimme, J. Chem. Phys. 156, 134105 (2022).",
    ),
    660: (
        "HYB_MGGA_XC_R2SCAN0",
        "M. Bursch, H. Neugebauer, S. Ehlert, and S. Grimme, J. Chem. Phys. 156, 134105 (2022).",
    ),
    661: (
        "HYB_MGGA_XC_R2SCAN50",
        "M. Bursch, H. Neugebauer, S. Ehlert, and S. Grimme, J. Chem. Phys. 156, 134105 (2022).",
    ),
    400: (
        "HYB_GGA_XC_LC_BLYP",
        "Y. Tawada, T. Tsuneda, S. Yanagisawa, T. Yanai, and K. Hirao, J. Chem. Phys. 120, 8425 (2004).",
    ),
    433: (
        "HYB_GGA_XC_CAM_B3LYP",
        "T. Yanai, D. P. Tew, and N. C. Handy, Chem. Phys. Lett. 393, 51 (2004).",
    ),
    463: (
        "HYB_GGA_XC_WB97",
        "J.-D. Chai and M. Head-Gordon, J. Chem. Phys. 128, 084106 (2008).",
    ),
    464: (
        "HYB_GGA_XC_WB97X",
        "J.-D. Chai and M. Head-Gordon, J. Chem. Phys. 128, 084106 (2008).",
    ),
    471: (
        "HYB_GGA_XC_WB97X_D",
        "J.-D. Chai and M. Head-Gordon, Phys. Chem. Chem. Phys. 10, 6615 (2008).",
    ),
    399: (
        "HYB_GGA_XC_WB97X_D3",
        "Y.-S. Lin, G.-D. Li, S.-P. Mao, and J.-D. Chai, J. Chem. Theory Comput. 9, 263 (2013).",
    ),
    466: (
        "HYB_GGA_XC_WB97X_V",
        "N. Mardirossian and M. Head-Gordon, Phys. Chem. Chem. Phys. 16, 9904 (2014).",
    ),
    531: (
        "HYB_MGGA_XC_WB97M_V",
        "N. Mardirossian and M. Head-Gordon, J. Chem. Phys. 144, 214110 (2016).",
    ),
    900466: (
        "HYB_GGA_XC_WB97X_RV",
        "N. Mardirossian, L. Ruiz Pestana, J. C. Womack, C.-K. Skylaris, T. Head-Gordon, and M. Head-Gordon, "
        "J. Phys. Chem. Lett. 8, 35 (2017).",
    ),
    900531: (
        "HYB_MGGA_XC_WB97M_RV",
        "N. Mardirossian, L. Ruiz Pestana, J. C. Womack, C.-K. Skylaris, T. Head-Gordon, and M. Head-Gordon, "
        "J. Phys. Chem. Lett. 8, 35 (2017).",
    ),
}

# Global hybrids implemented natively: LibXC ID → (exact-exchange fraction, semilocal components).
# The semilocal part is the coefficient-weighted sum of the listed functionals; the exact
# exchange fraction scales the (RI) exchange matrix K in the SCF.
#   B3LYP  = 0.20 E_x^HF + 0.08 LDA_X + 0.72 B88 + 0.19 VWN(RPA) + 0.81 LYP   (LibXC/PySCF definition)
#   B3LYP5 = same with VWN5 correlation
#   PBE0   = 0.25 E_x^HF + 0.75 PBE_X + PBE_C
_HYBRID_FUNCTIONALS = {
    402: (0.20, ((0.08, 1), (0.72, 106), (0.19, 8), (0.81, 131))),
    475: (0.20, ((0.08, 1), (0.72, 106), (0.19, 7), (0.81, 131))),
    406: (0.25, ((0.75, 101), (1.00, 130))),
    264: (0.25, ((0.75, 263),)),                    # SCAN0 exchange; the correlation is MGGA_C_SCAN
    396: (0.25, ((0.75, 202), (1.00, 231))),
    457: (0.10, ((0.90, 202), (1.00, 231))),
    659: (0.10, ((0.90, 497), (1.00, 498))),
    660: (0.25, ((0.75, 497), (1.00, 498))),
    661: (0.50, ((0.50, 497), (1.00, 498))),
}

# Range-separated hybrids implemented natively: LibXC ID → (omega in 1/bohr, exact-exchange fraction at short range,
# exact-exchange fraction at long range, semilocal components). The exchange matrix of the SCF is
#   short * K[erfc(omega r)/r] + long * K[erf(omega r)/r] = short * K[1/r] + (long - short) * K[erf(omega r)/r].
_RANGE_SEPARATED_HYBRIDS = {
    433: (0.33, 0.19, 0.65, ((0.35, 106), (0.46, SR_B88_033), (0.19, 7), (0.81, 131))),
    400: (0.33, 0.0, 1.0, ((1.00, SR_B88_033), (1.00, 131))),
    463: (0.4, 0.0, 1.0, ((1.00, 463),)),
    464: (0.3, 0.157706, 1.0, ((1.00, 464),)),
    471: (0.2, 0.222036, 1.0, ((1.00, 471),)),
    399: (0.25, 0.195728, 1.0, ((1.00, 399),)),
    466: (0.3, 0.167, 1.0, ((1.00, 466),)),
    531: (0.3, 0.15, 1.0, ((1.00, 531),)),
    900466: (0.3, 0.167, 1.0, ((1.00, 466),)),
    900531: (0.3, 0.15, 1.0, ((1.00, 531),)),
}

# Functionals without exact exchange that are sums of other native functionals (plus nonlocal correlation)
_SEMILOCAL_SUMS = {
    255: ((1.00, 144), (1.00, 130)),
    900255: ((1.00, 144), (1.00, 130)),
    292: ((1.00, 267),),
    584: ((1.00, 267),),
    900254: ((1.00, 254),),
    900498: ((1.00, 498),),
}

# Nonlocal correlation that belongs to a functional: LibXC ID → (kernel, b, C)
_NONLOCAL_CORRELATION = {
    255: ('vv10', 5.9, 0.0093),
    900255: ('rvv10', 6.3, 0.0093),
    254: ('vv10', 6.0, 0.01),
    900254: ('rvv10', 6.0, 0.01),
    292: ('rvv10', 15.7, 0.0093),
    584: ('vv10', 14.0, 0.0093),
    900498: ('rvv10', 11.95, 0.0093),
    466: ('vv10', 6.0, 0.01),
    531: ('vv10', 6.0, 0.01),
    900466: ('rvv10', 6.2, 0.01),
    900531: ('rvv10', 6.2, 0.01),
}

# LibXC functionals with the rVV10 kernel; LibXC only gives b and C and does not tell the two kernels apart
_LIBXC_RVV10_IDS = frozenset((292, 652, 703))

# Reverse map: upper-cased canonical name → LibXC ID
_NAME_TO_ID = {name.upper(): fid for fid, (name, _) in _FUNCTIONAL_DATA.items()}

# Common shorthand → list of LibXC IDs (exchange first, then correlation)
_ALIAS_TO_IDS = {
    "PBE":      [101, 130],   # GGA_X_PBE     + GGA_C_PBE
    "PBESOL":   [116, 133],   # GGA_X_PBE_SOL + GGA_C_PBE_SOL
    "RPBE":     [117, 130],   # GGA_X_RPBE    + GGA_C_PBE  (RPBE uses PBE correlation)
    "PW91":     [109, 134],   # GGA_X_PW91    + GGA_C_PW91
    "BP86":     [106, 132],   # GGA_X_B88     + GGA_C_P86
    "BLYP":     [106, 131],   # GGA_X_B88     + GGA_C_LYP
    "B3LYP":    [402],        # HYB_GGA_XC_B3LYP  (single xc functional, 20% exact exchange)
    "B3LYP5":   [475],        # HYB_GGA_XC_B3LYP5 (VWN5 correlation)
    "PBE0":     [406],        # HYB_GGA_XC_PBEH   (25% exact exchange)
    "PBEH":     [406],
    "PBE1PBE":  [406],
    "LDA":      [1,   7],     # LDA_X         + LDA_C_VWN  (most common LDA combo)
    "SVWN":     [1,   7],     # synonym for LDA/VWN
    "SVWN5":    [1,   7],
    "SPZ":      [1,   9],     # LDA_X         + LDA_C_PZ
    "SPZMOD":   [1,   10],    # LDA_X         + LDA_C_PZ_MOD
    "SPW":      [1,  12],     # LDA_X         + LDA_C_PW
    "SPWMOD":   [1,  13],     # LDA_X         + LDA_C_PW_MOD
    "R2SCAN":   [497, 498],   # MGGA_X_R2SCAN   + MGGA_C_R2SCAN
    "TPSS":     [202, 231],   # MGGA_X_TPSS     + MGGA_C_TPSS
    "TASK":     [707, 7],        # MGGA_X_TASK  + LDA_C_VWN  
    "MN12L":    [227, 74],    # MGGA_X_MN12_L   + MGGA_C_MN12_L
    "MN12-L":   [227, 74],
    "M06L":     [203, 233],   # MGGA_X_M06_L    + MGGA_C_M06_L
    "M06-L":    [203, 233],
    "M11L":     [226, 75],    # MGGA_X_M11_L    + MGGA_C_M11_L
    "M11-L":    [226, 75],
    "REVTPSS":  [212, 241],   # MGGA_X_REVTPSS  + MGGA_C_REVTPSS
    "SCANL":    [700, 702],   # MGGA_X_SCANL    + MGGA_C_SCANL
    "R2SCANL":  [718, 719],   # MGGA_X_R2SCANL  + MGGA_C_R2SCANL
    "R2SCAN01": [645, 642],   # MGGA_X_R2SCAN01 + MGGA_C_R2SCAN01
    "SCAN":     [263, 267],   # MGGA_X_SCAN     + MGGA_C_SCAN
    # hybrid meta-GGAs
    "SCAN0":    [264, 267],   # HYB_MGGA_X_SCAN0 (25% exact exchange) + MGGA_C_SCAN
    "TPSSH":    [457],        # 10% exact exchange
    "TPSS0":    [396],        # 25%
    "R2SCANH":  [659],        # 10%
    "R2SCAN0":  [660],        # 25%
    "R2SCAN50": [661],        # 50%
    # range-separated hybrids
    "CAM-B3LYP": [433], "CAMB3LYP": [433], "CAM_B3LYP": [433],
    "LC-BLYP":  [400], "LCBLYP": [400], "LC_BLYP": [400],
    "WB97":     [463],
    "WB97X":    [464],
    "WB97X-D":  [471], "WB97XD": [471], "WB97X_D": [471],        # without its empirical dispersion energy
    "WB97X-D3": [399], "WB97XD3": [399], "WB97X_D3": [399],      # without its empirical dispersion energy
    # with nonlocal correlation: VV10
    "VV10":     [255],
    "SCAN-VV10": [263, 584], "SCAN_VV10": [263, 584],
    "B97M-V":   [254], "B97MV": [254], "B97M_V": [254],
    "WB97X-V":  [466], "WB97XV": [466], "WB97X_V": [466],
    "WB97M-V":  [531], "WB97MV": [531], "WB97M_V": [531],
    # with nonlocal correlation: rVV10
    "RVV10":    [900255],
    "SCAN-RVV10": [263, 292], "SCAN_RVV10": [263, 292], "SCAN+RVV10": [263, 292],
    "R2SCAN-RVV10": [497, 900498], "R2SCAN_RVV10": [497, 900498], "R2SCAN+RVV10": [497, 900498],
    "B97M-RV":  [900254], "B97MRV": [900254], "B97M_RV": [900254],
    "WB97X-RV": [900466], "WB97XRV": [900466], "WB97X_RV": [900466],
    "WB97M-RV": [900531], "WB97MRV": [900531], "WB97M_RV": [900531],
}


# LibXC family codes (XC_FAMILY_LDA/GGA/MGGA and their HYB_ variants) -> semilocal family
LIBXC_FAMILY_TO_SEMILOCAL = {1: 1, 2: 2, 4: 4, 32: 2, 64: 4, 128: 1}


def xc_semilocal_family(funcids, use_libxc=False):
    """
    Highest semilocal family (1 LDA, 2 GGA, 4 mGGA) of a list of functional IDs, i.e.
    whether the XC quadrature needs AO gradients (GGA) or also tau (mGGA).  With
    ``use_libxc`` the families are taken from pylibxc (hybrids map to their semilocal
    family), otherwise from the native tables.
    """
    from .skala_iface import is_skala
    if is_skala(funcids):
        # Skala consumes rho, grad rho and tau, so the quadrature needs exactly what a meta-GGA needs.
        return 4
    ids = [funcids] if isinstance(funcids, int) else list(funcids)
    if use_libxc:
        import pylibxc
        return max(LIBXC_FAMILY_TO_SEMILOCAL[pylibxc.LibXCFunctional(int(fid), 'unpolarized').get_family()] for fid in ids)
    return max(get_semilocal_family(int(fid)) for fid in ids)


def is_hybrid(funcid: int) -> bool:
    """True for the natively implemented functionals with exact exchange (global and range-separated hybrids)."""
    return funcid in _HYBRID_FUNCTIONALS or funcid in _RANGE_SEPARATED_HYBRIDS


def is_range_separated(funcid: int) -> bool:
    """True for the natively implemented range-separated hybrids (CAM-B3LYP, the wB97 family, ...)."""
    return funcid in _RANGE_SEPARATED_HYBRIDS


def get_exx_coefficient(funcid: int) -> float:
    """
    Exact-exchange fraction of a natively implemented global hybrid, 0.0 for a functional without exact exchange.
    A range-separated hybrid has no single fraction: see :func:`get_exact_exchange`.
    """
    if funcid in _RANGE_SEPARATED_HYBRIDS:
        raise ValueError(_FUNCTIONAL_DATA[funcid][0] + ' is a range-separated hybrid: use get_exact_exchange.')
    return _HYBRID_FUNCTIONALS[funcid][0] if funcid in _HYBRID_FUNCTIONALS else 0.0


def get_exact_exchange(funcids, use_libxc=False):
    """
    The exact exchange of a functional (an ID or a list of IDs): ``(short, long, omega)``, the fractions at short
    and at long range and the range-separation parameter in 1/bohr. The exchange matrix of the functional is
    ``short K[1/r] + (long - short) K[erf(omega r)/r]``; a global hybrid has ``short == long`` and ``omega = 0``.

    With ``use_libxc`` the numbers are those of pylibxc.
    """
    ids = [funcids] if isinstance(funcids, int) else list(funcids)
    short = 0.0
    long = 0.0
    omega = 0.0
    for fid in ids:
        fid = int(fid)
        if use_libxc:
            s, l, w = _libxc_exact_exchange(fid)
        elif fid in _RANGE_SEPARATED_HYBRIDS:
            w, s, l, _ = _RANGE_SEPARATED_HYBRIDS[fid]
        else:
            s = l = get_exx_coefficient(fid)
            w = 0.0
        if w > 0.0 and omega > 0.0 and w != omega:
            raise NotImplementedError('The functionals of one calculation must share one range-separation parameter.')
        short += s
        long += l
        omega = max(omega, w)
    return short, long, omega


def _libxc_exact_exchange(funcid):
    """``(short, long, omega)`` of a LibXC functional (LibXC gives the fraction of 1/r and the one added at short
    range); zeros without exact exchange."""
    import pylibxc
    fn = pylibxc.LibXCFunctional(int(funcid), 'unpolarized')
    # pylibxc has two interfaces: _hyb_type (none, global, error function, then the unsupported kinds), or the family
    # of the functional (HYB_GGA, HYB_MGGA, HYB_LDA) with the flags XC_FLAGS_HYB_CAM (256, the error function), _CAMY
    # (512), _LC (2048) and _LCY (4096). They are read from _flags: since pylibxc 7.2, _have_cam is only True or False.
    kind = getattr(fn, '_hyb_type', None)
    if kind is None:
        attenuation = fn._flags & (256 | 512 | 2048 | 4096)
        kind = 0 if fn.get_family() not in (32, 64, 128) else 2 if attenuation & 256 else 3 if attenuation else 1
    if kind == 0:
        return 0.0, 0.0, 0.0
    if kind == 1:
        fraction = fn.get_hyb_exx_coef()
        return fraction, fraction, 0.0
    if kind == 2:
        omega, full, short_only = fn.get_cam_coef()
        return full + short_only, full, omega
    raise NotImplementedError(
        'LibXC functional ' + fn.get_name() + ' is a double hybrid or attenuates the exact exchange with a Yukawa or '
        'Gaussian function; PyFock implements global hybrids and the error function (CAM-B3LYP, wB97X-V, HSE06, '
        'LC-wPBE, ...).')


def get_nonlocal_correlation(funcids, use_libxc=False):
    """
    The nonlocal correlation of a functional (an ID or a list of IDs): ``(kernel, b, C)`` with the kernel ``'vv10'``
    or ``'rvv10'``, or None. With ``use_libxc``, b and C are those of pylibxc.
    """
    ids = [funcids] if isinstance(funcids, int) else list(funcids)
    found = None
    for fid in ids:
        fid = int(fid)
        nlc = None
        if use_libxc:
            import pylibxc
            fn = pylibxc.LibXCFunctional(fid, 'unpolarized')
            if getattr(fn, '_have_vv10', 0):
                b, c = fn.get_vv10_coef()
                nlc = ('rvv10' if fid in _LIBXC_RVV10_IDS else 'vv10', float(b), float(c))
        else:
            nlc = _NONLOCAL_CORRELATION.get(fid)
        if nlc is not None:
            if found is not None:
                raise ValueError('Two of the functionals bring their own nonlocal correlation.')
            found = nlc
    return found


def is_pyfock_only(funcid: int) -> bool:
    """Whether the ID is one of PyFock's own (functionals that LibXC does not have, e.g. wB97M-rV)."""
    return int(funcid) >= 900000


_NONLOCAL_CITATIONS = {
    'vv10': 'O. A. Vydrov, T. Van Voorhis, "Nonlocal van der Waals density functional: The simpler the better", '
            'J. Chem. Phys. 133, 244103 (2010). doi:10.1063/1.3521275',
    'rvv10': 'R. Sabatini, T. Gorni, S. de Gironcoli, "Nonlocal van der Waals density functional made simple and '
             'efficient", Phys. Rev. B 87, 041108(R) (2013). doi:10.1103/PhysRevB.87.041108',
}


def nonlocal_correlation_citation(kernel: str) -> str:
    """Reference of a nonlocal correlation kernel (``'vv10'`` or ``'rvv10'``)."""
    return _NONLOCAL_CITATIONS[kernel]


def empirical_dispersion_note(funcids) -> str:
    """A note for functionals that were parametrized together with an empirical dispersion energy, which is not part
    of the functional itself; an empty string for all others."""
    ids = [funcids] if isinstance(funcids, int) else list(funcids)
    if 471 in ids:
        return ('Note: wB97X-D was parametrized together with the empirical dispersion energy of Chai and Head-Gordon '
                '(2008), which is NOT included in the energies below.')
    if 399 in ids:
        return ("Note: wB97X-D3 was parametrized together with the D3 dispersion energy with zero damping, which is NOT "
                "included in the energies below.")
    return ''


def get_hybrid_components(funcid: int):
    """
    Semilocal components ``((coef, LibXC ID), ...)`` of a functional: the terms of a hybrid or of another sum of
    native functionals, ``((1.0, funcid),)`` for a functional with a kernel of its own.
    """
    if funcid in _HYBRID_FUNCTIONALS:
        return _HYBRID_FUNCTIONALS[funcid][1]
    if funcid in _RANGE_SEPARATED_HYBRIDS:
        return _RANGE_SEPARATED_HYBRIDS[funcid][3]
    return _SEMILOCAL_SUMS.get(funcid, ((1.0, funcid),))


def get_semilocal_family(funcid: int) -> int:
    """Family (1 LDA, 2 GGA, 4 mGGA) of the semilocal part, i.e. the highest family among the components."""
    return max(_SEMILOCAL_KERNEL_FAMILY.get(fid, _FUNCTIONAL_FAMILY[fid]) for _, fid in get_hybrid_components(funcid))


def get_functional_id(name: str) -> int:
    """
    Return the LibXC ID for a functional given its canonical name.

    Parameters
    ----------
    name : str
        Canonical LibXC-style name, e.g. ``"GGA_X_PBE"`` or ``"LDA_X"``.
        Case-insensitive.

    Returns
    -------
    int
        LibXC functional ID.

    Raises
    ------
    KeyError
        If the name is not recognised.

    Examples
    --------
    >>> get_functional_id("GGA_X_PBE")
    101
    >>> get_functional_id("lda_x")
    1
    """
    key = name.strip().upper()
    if key not in _NAME_TO_ID:
        raise KeyError(
            f"Unknown functional name '{name}'. "
            f"Available names: {sorted(_NAME_TO_ID.keys())}"
        )
    return _NAME_TO_ID[key]


def get_functional_citation(funcid: int) -> str:
    """
    Return the primary literature citation for a functional given its LibXC ID.

    Parameters
    ----------
    funcid : int
        LibXC functional ID (e.g. 101 for GGA_X_PBE).

    Returns
    -------
    str
        Citation string.

    Raises
    ------
    KeyError
        If the ID is not recognised.

    Examples
    --------
    >>> print(get_functional_citation(101))
    J. P. Perdew, K. Burke, and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996).
    """
    if funcid not in _FUNCTIONAL_DATA:
        raise KeyError(
            f"Unknown functional ID {funcid}. "
            f"Available IDs: {sorted(_FUNCTIONAL_DATA.keys())}"
        )
    _, citation = _FUNCTIONAL_DATA[funcid]
    return citation


def resolve_functional(name: str):
    """
    Resolve a common functional shorthand or canonical name to a list of LibXC IDs.

    For shorthands like ``"PBE"`` the function returns the conventional
    exchange + correlation pair.  For canonical LibXC names like
    ``"GGA_X_PBE"`` it returns a single-element list.

    Parameters
    ----------
    name : str
        Common shorthand (e.g. ``"PBE"``, ``"BLYP"``, ``"LDA"``) or a
        canonical LibXC name (e.g. ``"GGA_X_PBE"``).  Case-insensitive.

    Returns
    -------
    list[int]
        One or more LibXC functional IDs.

    Raises
    ------
    KeyError
        If the name cannot be resolved.

    Examples
    --------
    >>> resolve_functional("PBE")
    [101, 130]
    >>> resolve_functional("GGA_X_PBE")
    [101]
    >>> resolve_functional("BLYP")
    [106, 131]
    """
    key = name.strip().upper()

    # 1. Try common aliases first
    if key in _ALIAS_TO_IDS:
        return list(_ALIAS_TO_IDS[key])

    # 2. Try canonical name
    if key in _NAME_TO_ID:
        return [_NAME_TO_ID[key]]

    raise KeyError(
        f"Cannot resolve functional '{name}'. "
        f"Known aliases: {sorted(_ALIAS_TO_IDS.keys())}. "
        f"Known canonical names: {sorted(_NAME_TO_ID.keys())}."
    )



def check_implemented(funcid):
    """
    Check if the given functional ID is implemented in PyFock.

    Parameters
    ----------
    funcid : int
        LibXC-style functional ID (e.g., 1 for LDA_X, 101 for GGA_X_PBE).

    Raises
    ------
    SystemExit
        If the functional ID is not supported by PyFock, prints an error and exits.

    Notes
    -----
    Implemented functional IDs in PyFock:
        - 1   : LDA_X
        - 7   : LDA_C_VWN
        - 12  : LDA_C_PW
        - 13  : LDA_C_PW_MOD
        - 101 : GGA_X_PBE
        - 106 : GGA_X_B88
        - 130 : GGA_C_PBE
        - 131 : GGA_C_LYP
    For unsupported functionals, you can use LibXC directly.
    """
    if funcid not in _IMPLEMENTED_IDS:
        print(
            "ERROR: The specified functional is not implemented in PyFock. "
            "You need to use LibXC to calculate the functional values."
        )
        exit()


def get_implemented_ids():
    return sorted(_IMPLEMENTED_IDS)


# Functionals that exist as scalar kernels only (compiled for arrays on the CPU and on the GPU)
_POINTWISE_ONLY_IDS = frozenset((144, 254, 263, 267, 399, 463, 464, 466, 471, 531, SR_B88_033))


def func_compute(funcid, rho, sigma=None, tau=None, use_gpu=True):
    """
    Compute exchange-correlation energy and potential using the specified functional.

    Parameters
    ----------
    funcid : int
        Identifier for the XC functional. Matches LibXC IDs:
            - 1   : LDA_X
            - 7   : LDA_C_VWN
            - 9   : LDA_C_PZ
            - 10  : LDA_C_PZ_MOD
            - 12  : LDA_C_PW
            - 13  : LDA_C_PW_MOD
            - 101 : GGA_X_PBE
            - 106 : GGA_X_B88
            - 109 : GGA_X_PW91
            - 116 : GGA_X_PBE_SOL
            - 117 : GGA_X_RPBE
            - 130 : GGA_C_PBE
            - 131 : GGA_C_LYP
            - 132 : GGA_C_P86
            - 133 : GGA_C_PBE_SOL
            - 134 : GGA_C_PW91

    rho : ndarray
        Electron density array.

    sigma : ndarray, optional
        Gradient of the density (∇ρ·∇ρ), required for GGA functionals.

    use_gpu : bool, default=True
        Whether to use CuPy (GPU) versions of the functionals.

    Returns
    -------
    energy_density : ndarray
        The exchange-correlation energy density at each grid point.

    potential : ndarray or tuple
        The XC potential (and sigma-derivative for GGA).

    Raises
    ------
    SystemExit
        If the functional is not implemented in PyFock.
    """

    # ── Dispatch tables (built once, cached by Python) ────────────────────
    _LDA_CPU = {
        1:  lda_x,
        7:  lda_c_vwn,
        8:  lda_c_vwn_rpa,
        9:  lda_c_pz,
        10: lda_c_pz_mod,
        12: lda_c_pw,
        13: lda_c_pw_mod,
    }

    _LDA_GPU = {
        1:  lda_x_cupy,
        7:  lda_c_vwn_cupy,
        8:  lda_c_vwn_rpa_cupy,
        9:  lda_c_pz_cupy,
        10: lda_c_pz_mod_cupy,
        12: lda_c_pw_cupy,
        13: lda_c_pw_mod_cupy,
    }

    _GGA_CPU = {
        101: gga_x_pbe,
        106: gga_x_b88,
        109: gga_x_pw91,
        116: gga_x_pbe_sol,
        117: gga_x_rpbe,
        130: gga_c_pbe,
        131: gga_c_lyp,
        132: gga_c_p86,
        133: gga_c_pbe_sol,
        134: gga_c_pw91,
    }

    _GGA_GPU = {
        101: gga_x_pbe_cupy,
        106: gga_x_b88_cupy,
        109: gga_x_pw91_cupy,
        116: gga_x_pbe_sol_cupy,
        117: gga_x_rpbe_cupy,
        130: gga_c_pbe_cupy,
        131: gga_c_lyp_cupy,
        132: gga_c_p86_cupy,
        133: gga_c_pbe_sol_cupy,
        134: gga_c_pw91_cupy,
    }

    _MGGA_CPU = {
        202: mgga_x_tpss,
        203: mgga_x_m06_l,
        231: mgga_c_tpss,
        233: mgga_c_m06_l,
        497: mgga_x_r2scan,
        498: mgga_c_r2scan,
        707: mgga_x_task,
    }

    _MGGA_GPU = {
        202: mgga_x_tpss_cupy,
        203: mgga_x_m06_l_cupy,
        231: mgga_c_tpss_cupy,
        233: mgga_c_m06_l_cupy,
        497: mgga_x_r2scan_cupy,
        498: mgga_c_r2scan_cupy,
        707: mgga_x_task_cupy,
    }

    # ── Look up and call ──────────────────────────────────────────────────
    if use_gpu:
        lda_table, gga_table, mgga_table = _LDA_GPU, _GGA_GPU, _MGGA_GPU
    else:
        lda_table, gga_table, mgga_table = _LDA_CPU, _GGA_CPU, _MGGA_CPU
    components = get_hybrid_components(funcid)
    if components != ((1.0, funcid),):
        # Semilocal part of a hybrid (or another sum): coefficient-weighted sum of its components.
        # (The exact exchange and the nonlocal correlation are added in the SCF.)
        family = get_semilocal_family(funcid)
        e = 0.0
        vrho = 0.0
        vsigma = 0.0
        vtau = 0.0
        for coef, fid in components:
            ffam = get_semilocal_family(fid)
            if ffam == 4:
                ret = func_compute(fid, rho, sigma=sigma, tau=tau, use_gpu=use_gpu)
            elif ffam == 2:
                ret = func_compute(fid, rho, sigma=sigma, use_gpu=use_gpu)
            else:
                ret = func_compute(fid, rho, use_gpu=use_gpu)
            e = e + coef * ret[0]
            vrho = vrho + coef * ret[1]
            if ffam >= 2:
                vsigma = vsigma + coef * ret[2]
            if ffam == 4:
                vtau = vtau + coef * ret[3]
        if family == 1:
            return e, vrho
        if family == 2:
            return e, vrho, vsigma
        return e, vrho, vsigma, vtau

    if funcid in lda_table:
        return lda_table[funcid](rho)

    if funcid in gga_table:
        if sigma is None:
            raise ValueError(
                f"GGA functional (ID {funcid}) requires 'sigma' (∇ρ·∇ρ), "
                f"but sigma=None was provided."
            )
        return gga_table[funcid](rho, sigma)

    if funcid in mgga_table:
        if sigma is None or tau is None:
            raise ValueError(
                f"MGGA functional (ID {funcid}) requires 'sigma' and 'tau', "
                f"but sigma={sigma is not None} and tau={tau is not None} were provided."
            )
        return mgga_table[funcid](rho, sigma, tau)

    if funcid in _POINTWISE_ONLY_IDS:
        if sigma is None or (tau is None and funcid not in POINTWISE_GGA_IDS):
            raise ValueError(f"Functional ID {funcid} requires 'sigma' (and 'tau' for a meta-GGA).")
        if use_gpu:
            from pyfock.XC.pointwise_cupy import eval_pointwise_cupy
            return eval_pointwise_cupy(funcid, rho, sigma, tau)
        return eval_pointwise_arrays(funcid, rho, sigma, tau)

    # ── Functional not found ──────────────────────────────────────────────
    name = _FUNCTIONAL_DATA.get(funcid, (f"ID={funcid}",))[0]
    raise NotImplementedError(
        f"Functional '{name}' (LibXC ID {funcid}) is not implemented in PyFock. "
        f"Use LibXC to compute this functional.\n"
        f"Implemented IDs: {get_implemented_ids()}"
    )

def get_family(funcid: int) -> int:
    """
    Return the family of a functional given its LibXC ID.

    Parameters
    ----------
    funcid : int
        LibXC functional ID.

    Returns
    -------
    int
        1 = LDA, 2 = GGA, 3 = Hybrid, 4 = mGGA

    Raises
    ------
    KeyError
        If the functional ID is not recognised.

    Examples
    --------
    >>> get_family(1)
    1
    >>> get_family(101)
    2
    """
    if funcid not in _FUNCTIONAL_FAMILY:
        raise KeyError(
            f"Unknown functional ID {funcid}. "
            f"Available IDs: {sorted(_FUNCTIONAL_FAMILY.keys())}"
        )
    return _FUNCTIONAL_FAMILY[funcid]
