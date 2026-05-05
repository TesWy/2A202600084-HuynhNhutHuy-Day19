# Reflection - Lab 19

**Ten:** Huỳnh Nhựt Huy  
**Ma hoc vien:** 2A202600084  
**Cohort:** A20-K1  
**Path da chay:** lite

---

## Cau hoi (<= 200 chu)

Tren golden set 50 queries, BM25 rat manh voi `exact` queries vi query chua dung keyword ky thuat trong corpus. Semantic search giup bat y nghia, nhung voi model `BAAI/bge-small-en-v1.5`, Vietnamese paraphrase chua phai diem manh nen ket qua `paraphrase` khong vuot troi. Hybrid RRF thang trung binh: keyword 77.8%, semantic 73.2%, hybrid 78.6%; dac biet `mixed` dat 100.0% vi ket hop duoc ca lexical signal va semantic signal. Toi se khong dung hybrid khi query gan nhu toan exact keyword, latency/cost rat chat, hoac embedding model khong phu hop ngon ngu/domain. Khi do pure BM25 hoac pure vector co the don gian va on dinh hon.

---

## Dieu ngac nhien nhat khi lam lab nay

Hybrid khong can model phuc tap van co the tang do robust neu RRF dung cong thuc va co warm-up/cache hop ly.

---

## Bonus challenge

- [x] Da lam bonus (xem `bonus/`)
- [ ] Pair work voi: solo
