"""Security recommendations.

Method (stated plainly): recommendations are produced by a *rule-based playbook*
that is driven by the model's output - which threat types were detected, how
severe they are, which sources/ports are involved. It is not a language model
and it does not know your environment, so treat it as a starting checklist.

All actions are defensive and are suggestions for a human operator. CyberShield
AI does not change firewalls, block addresses or touch any system.
"""
from __future__ import annotations

import pandas as pd

from .config import ANOMALOUS, NORMAL
from .scoring import overall_risk, severity_label

PLAYBOOK = {
    "DoS/DDoS": {
        "summary": "Very high packet rates with tiny payloads and little return traffic, typical of flooding or low-and-slow resource exhaustion.",
        "actions": [
            "Enable rate limiting and connection throttling on the affected service or load balancer.",
            "Turn on SYN-cookie / SYN-flood protection and review connection-table limits.",
            "If the flood is volumetric, contact your ISP or use an upstream DDoS-mitigation / CDN service.",
            "Check capacity and health of the targeted servers; prepare a failover plan.",
            "After verifying the sources are not legitimate, consider temporary firewall deny rules (manual action).",
        ],
    },
    "Port Scan": {
        "summary": "Many very short probe flows to many ports - typically reconnaissance that precedes an attack.",
        "actions": [
            "Confirm whether the source is an authorised vulnerability scanner; if not, treat it as hostile reconnaissance.",
            "Close or firewall any port that does not need to be internet-facing; use default-deny rules.",
            "Alert on the source in your IDS/SIEM and watch for follow-up exploitation attempts.",
            "Verify the services on the probed ports are patched and hardened.",
        ],
    },
    "Brute Force": {
        "summary": "Repeated, similarly-shaped login-style sessions against SSH/FTP/RDP/Telnet.",
        "actions": [
            "Enforce multi-factor authentication and account lockout / progressive delays.",
            "Disable password logins for SSH (use keys); close Telnet/FTP if unused.",
            "Restrict remote-access services to a VPN or an allow-list of addresses.",
            "Review authentication logs for any *successful* login from the same source; rotate credentials if found.",
        ],
    },
    "Botnet": {
        "summary": "Small, regular, long-lived exchanges with an external host on unusual ports - consistent with command-and-control beaconing.",
        "actions": [
            "Treat the internal host as potentially compromised: verify, then isolate it from the network.",
            "Run an endpoint (EDR/antivirus) scan and inspect running processes and scheduled tasks.",
            "Check DNS/proxy logs for the destination; block outbound access to confirmed C2 addresses.",
            "Reset credentials used on the host; re-image it if compromise is confirmed.",
        ],
    },
    "Web Attack": {
        "summary": "Web-port flows with unusually large request payloads, which can indicate injection, XSS or scripted probing.",
        "actions": [
            "Enable or tune a Web Application Firewall (SQL-injection / XSS rule sets).",
            "Review web-server access logs for the flagged times and sources.",
            "Validate and sanitise inputs; apply patches to the web framework and plug-ins.",
            "Rate-limit the source and make sure admin pages are not publicly exposed.",
        ],
    },
    ANOMALOUS: {
        "summary": "Flows the classifier considers normal but the Isolation Forest finds statistically unusual - possibly a new or unknown pattern, or a rare-but-harmless event.",
        "actions": [
            "Have an analyst review these flows with asset context (what is the host, what is normal for it?).",
            "With authorisation, capture packets for a recurring flow to inspect it further.",
            "If confirmed malicious or benign, add labelled examples and retrain so the model learns it.",
        ],
    },
}
GENERIC = {
    "summary": "A traffic class from your dataset that has no built-in playbook entry.",
    "actions": [
        "Review the flagged flows and identify the service and hosts involved.",
        "Correlate with firewall, server and endpoint logs.",
        "Apply least-privilege and patching hygiene to the affected systems.",
    ],
}


def generate_recommendations(scored: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """One recommendation block per detected threat type, most severe first."""
    sus = scored[scored["Verdict"] != NORMAL]
    out = []
    for verdict, grp in sus.groupby("Verdict"):
        play = PLAYBOOK.get(verdict, GENERIC)
        item = {
            "threat": verdict,
            "flows": int(len(grp)),
            "avg_risk": float(grp["Risk Score"].mean()),
            "max_risk": float(grp["Risk Score"].max()),
            "priority": severity_label(float(grp["Risk Score"].max())),
            "summary": play["summary"],
            "actions": list(play["actions"]),
            "top_sources": [], "top_targets": [], "top_ports": [],
        }
        if "Source IP" in grp:
            item["top_sources"] = list(grp["Source IP"].astype(str).value_counts().head(top_n).items())
        if "Destination IP" in grp:
            item["top_targets"] = list(grp["Destination IP"].astype(str).value_counts().head(top_n).items())
        if "Destination Port" in grp:
            item["top_ports"] = [(int(p), int(c)) for p, c in
                                 grp["Destination Port"].value_counts().head(top_n).items()]
        out.append(item)
    return sorted(out, key=lambda r: (r["max_risk"], r["flows"]), reverse=True)


def global_recommendations(scored: pd.DataFrame, synthetic: bool) -> list[str]:
    """Overall guidance based on the batch-level threat level."""
    level = overall_risk(scored)
    tips = []
    if level >= 60:
        tips.append("Threat level is HIGH: prioritise triage of the Critical/High alerts below and brief the on-call responder.")
    elif level >= 30:
        tips.append("Threat level is ELEVATED: review the flagged sources and confirm whether the activity is expected.")
    else:
        tips.append("Threat level is LOW: no urgent action indicated by this data; keep monitoring.")
    tips += [
        "Detection only: CyberShield AI raises alerts but does not block traffic. Any blocking or isolation must be performed by an operator using your firewall/EDR tools.",
        "Keep systems patched, enforce multi-factor authentication and maintain tested backups.",
        "Retrain periodically on traffic from your own network; models degrade as traffic changes.",
    ]
    if synthetic:
        tips.append("This analysis used SYNTHETIC demo data - it illustrates the workflow and says nothing about a real network.")
    return tips
