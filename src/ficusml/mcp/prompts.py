"""Template-uri de prompt pentru interpretarea rezultatelor modelului de risc telecom."""

INTERPRETATION_PROMPT = """Analizeaza urmatorul rezultat al modelului de risc financiar pentru un client de telecomunicatii:

Predictie model: {prediction}
Probabilitate risc (payment_delay=yes): {probability_yes:.1%}
Nivel risc calculat: {risk_level}
Apeluri la serviciul clienti: {number_customer_service_calls}
Plan international activ: {international_plan}

Te rog sa:
1. Explici ce inseamna acest rezultat in termeni de business
2. Identifici factorii de risc principali vizibili in datele de mai sus
3. Propui 2-3 actiuni concrete pe care echipa de retentie le poate lua
4. Estimezi impactul financiar potential daca riscul se materializeaza
"""

RISK_ADVICE_PROMPT = """Pe baza nivelului de risc "{risk_level}" pentru clientul cu urmatoarele caracteristici:

- Stat: {state}
- Vechime cont: {account_length} zile
- Plan international: {international_plan}
- Apeluri serviciu clienti: {number_customer_service_calls}
- Probabilitate intarziere plata: {probability_yes:.1%}

Genereaza un plan de actiune detaliat pentru echipa de Customer Success care sa includa:
1. Prioritatea interventiei (urgenta/medie/scazuta)
2. Canalul de contact recomandat (telefon/email/SMS/aplicatie)
3. Oferta sau mesajul recomandat
4. Termenul limita pentru interventie
5. Metrici de succes pentru aceasta interventie
"""
