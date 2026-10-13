use std::collections::HashMap;
use std::fs;
use std::path::Path;
use walkdir::WalkDir;

/// Patient id (phenopacket `id`) -> diagnosed disease ids (e.g. "OMIM:614959").
/// Reads `diseases[].term.id` (non-excluded) and `interpretations[].diagnosis.disease.id`.
pub fn load_diagnoses(root: &Path) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    for entry in WalkDir::new(root).into_iter().filter_map(Result::ok) {
        let p = entry.path();
        if p.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let Ok(text) = fs::read_to_string(p) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(id) = v["id"].as_str() else { continue };
        let mut dx: Vec<String> = Vec::new();
        for d in v["diseases"].as_array().into_iter().flatten() {
            if d["excluded"].as_bool() == Some(true) {
                continue;
            }
            if let Some(t) = d["term"]["id"].as_str() {
                dx.push(t.to_string());
            }
        }
        for i in v["interpretations"].as_array().into_iter().flatten() {
            if let Some(t) = i["diagnosis"]["disease"]["id"].as_str() {
                dx.push(t.to_string());
            }
        }
        dx.sort();
        dx.dedup();
        out.insert(id.to_string(), dx);
    }
    out
}

#[derive(Debug, Clone)]
pub struct PatientRank {
    pub patient: String,
    pub diagnosis: String,
    /// 1-based rank of the true disease. Ties are counted at their midpoint,
    /// so an algorithm that gives every disease the same score gets no credit.
    pub rank: f64,
    pub score: f64,
    pub n_tied: usize,
}

#[derive(Debug, Default)]
pub struct RankingReport {
    pub n_patients: usize,
    pub n_evaluated: usize,
    pub no_diagnosis: usize,
    pub diagnosis_not_in_diseases: usize,
    pub top1: f64,
    pub top3: f64,
    pub top10: f64,
    pub top100: f64,
    pub mrr: f64,
    pub median_rank: f64,
}

impl std::fmt::Display for RankingReport {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        writeln!(
            f,
            "patients: {} | evaluated: {} | no diagnosis: {} | diagnosis not among diseases: {}",
            self.n_patients, self.n_evaluated, self.no_diagnosis, self.diagnosis_not_in_diseases
        )?;
        writeln!(
            f,
            "top-1: {:.1}% | top-3: {:.1}% | top-10: {:.1}% | top-100: {:.1}%",
            100.0 * self.top1,
            100.0 * self.top3,
            100.0 * self.top10,
            100.0 * self.top100
        )?;
        write!(
            f,
            "MRR: {:.3} | median rank: {:.1}",
            self.mrr, self.median_rank
        )
    }
}

/// `disease_ids[d]` and `patient_ids[p]` must be in the same order as the score matrix.
/// `patient_scores(p)` returns the scores of patient `p` against every disease (len = disease_ids.len()).
/// Higher score = more similar. If a patient has several diagnoses, the best-ranked one counts.
pub fn evaluate_ranking(
    disease_ids: &[String],
    patient_ids: &[String],
    diagnoses: &HashMap<String, Vec<String>>,
    mut patient_scores: impl FnMut(usize) -> Vec<f64>,
) -> (RankingReport, Vec<PatientRank>) {
    let index: HashMap<&str, usize> = disease_ids
        .iter()
        .enumerate()
        .map(|(i, d)| (d.as_str(), i))
        .collect();
    let mut report = RankingReport {
        n_patients: patient_ids.len(),
        ..Default::default()
    };
    let mut ranks = Vec::new();

    for (p, pid) in patient_ids.iter().enumerate() {
        let dx = diagnoses.get(pid).map(Vec::as_slice).unwrap_or(&[]);
        if dx.is_empty() {
            report.no_diagnosis += 1;
            continue;
        }
        let targets: Vec<(usize, &String)> = dx
            .iter()
            .filter_map(|d| index.get(d.as_str()).map(|&i| (i, d)))
            .collect();
        if targets.is_empty() {
            report.diagnosis_not_in_diseases += 1;
            continue;
        }

        let scores = patient_scores(p);
        assert_eq!(
            scores.len(),
            disease_ids.len(),
            "score row has wrong length"
        );
        let best = targets
            .iter()
            .map(|&(i, d)| {
                let s = scores[i];
                let higher = scores.iter().filter(|&&x| x > s).count();
                let tied = scores.iter().filter(|&&x| x == s).count() - 1;
                PatientRank {
                    patient: pid.clone(),
                    diagnosis: d.clone(),
                    rank: 1.0 + higher as f64 + tied as f64 / 2.0,
                    score: s,
                    n_tied: tied,
                }
            })
            .min_by(|a, b| a.rank.total_cmp(&b.rank))
            .unwrap();
        ranks.push(best);
    }

    let n = ranks.len() as f64;
    report.n_evaluated = ranks.len();
    if n > 0.0 {
        let frac = |k: f64| ranks.iter().filter(|r| r.rank <= k).count() as f64 / n;
        report.top1 = frac(1.0);
        report.top3 = frac(3.0);
        report.top10 = frac(10.0);
        report.top100 = frac(100.0);
        report.mrr = ranks.iter().map(|r| 1.0 / r.rank).sum::<f64>() / n;
        let mut sorted: Vec<f64> = ranks.iter().map(|r| r.rank).collect();
        sorted.sort_by(f64::total_cmp);
        report.median_rank = sorted[sorted.len() / 2];
    }
    (report, ranks)
}
