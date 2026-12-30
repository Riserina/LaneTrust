# LaneTrust Session Identifier Map

This document maps the continuous recording sessions discussed in Sections 3.2, 4.1, and 6.2 of `paper/main.tex` to their exact session identifiers in the session-disjoint split protocol.

| Session ID | Split / Fold | Manuscript Description & Audited Statistics |
| :--- | :--- | :--- |
| `drv23_0516_s000` | $\mathcal{D}_{\mathrm{train}}$ / OOF Fold 2 | Intact 151-clip driver-23 training session of May 16 held out in Strict-OOF Fold 2 |
| `drv23_0517_s000` | $\mathcal{D}_{\mathrm{eval\_pool}}$ | Dominant driver-23 held-out session ($102/241$ clips, $60.6\%$ of $\mathcal{D}_{\mathrm{eval\_pool}}$ frames) |
| `drv161_0604_s000` | $\mathcal{D}_{\mathrm{eval\_pool}}$ | Driver-161 session exceeding $\alpha=0.05$ under UFLDv2-R18 LogReg ($0.0878$ within-pool, $0.1503$ under 9-session LOSO) |
| `drv182_0601_s015` | $\mathcal{D}_{\mathrm{eval\_pool}}$ | Driver-182 session exceeding $\alpha=0.05$ under SegLane-R34 LogReg within-pool ($0.1218$) |
| `drv182_0601_s016` | $\mathcal{D}_{\mathrm{eval\_pool}}$ | Driver-182 session exceeding $\alpha=0.05$ under SegLane-R34 LogReg within-pool ($0.1010$) |
