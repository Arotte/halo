import unittest
from halo_eval.scoring.contracts import score


class Evidence(unittest.TestCase):
    def evidence(self,quote,**fields):
        return dict(document_id="A",quote=quote,start=0,end=len(quote),**fields)

    def test_notice_requires_value_and_operative_term(self):
        quote="The customer must give at least 75 calendar days' written notice to end service."
        g=self.evidence(quote,value=75,override_id="A")
        base={"document_id":"A","value":75,"override_id":"A"}
        for fragment,expected in [("The customer must",0),("at least 75 calendar days' written notice to end service",1)]:
            self.assertEqual(score("C6",dict(base,quote=fragment),g,{"A":quote})["score"],expected)

    def test_fee_amount_alone_and_duplicate_are_not_full_credit(self):
        q="The courier delivery fee is USD 197."
        gold=self.evidence(q,item="courier delivery",usd=197)
        p={k:v for k,v in gold.items() if k not in ("start","end")}
        self.assertEqual(score("R2",[dict(p,quote="is USD 197.")],[gold],{"A":q})["score"],0)
        self.assertLess(score("R2",[p,p],[gold],{"A":q})["score"],1)
        self.assertEqual(score("R2",[dict(p,quote="The fee is USD 197.")],[gold],{"A":q})["quotes_valid"],False)

    def test_clean_and_abstention_are_distinct_from_format_errors(self):
        self.assertEqual(score("C3",[],[],{})["score"],1)
        self.assertEqual(score("C3",None,[],{})["score"],0)
        g={"verdict":"not_in_contract","quote":None,"document_id":None}
        self.assertEqual(score("C1",dict(g,explanation="The terms are silent."),g,{})["score"],1)
