const pool = require('../config/db');

const TYPES = ['income', 'expense', 'transfer', 'investment'];
const EXPENSE_CATEGORIES = [
  'Food', 'Transport', 'Shopping', 'Utilities',
  'Entertainment', 'Healthcare', 'Other',
];

// ---------- Helpers ----------

// Custom error: status code ke saath
class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const isValidId = (id) => Number.isInteger(Number(id)) && Number(id) > 0;

const isValidDate = (d) =>
  /^\d{4}-\d{2}-\d{2}$/.test(d) && !Number.isNaN(new Date(d).getTime());

// Balance change karo. Paisa kam padega to error.
// Credit Card ka balance negative ja sakta hai, baaki ka nahi.
const applyBalance=async (client ,accountId,delta,errorMessage)=>{
 const result=await client.query(
    `UPDATE accounts 
    SET balance =balance+$1::numeric
    WHERE id=$2
    AND (type='Credit Card OR balance +$1::numeric >=0)
    RETURNING id`,
    [delta,accountId]
 );
 if(result.rowCount===0){
    throw new HttpError(400,errorMessage);
 }
};


// ---------- CREATE ----------
const createTransaction = async (req, res) => {
  const {
    account_id, to_account_id, type, amount,
    category, payment_method, notes, transaction_date,
  } = req.body;

  const idempotencyKey =
    req.headers['idempotency-key'] || req.body.idempotency_key || null;

// 1. Validation (DB connection lene se pehle)
if(!TYPES.includes(type)){
    return res.status(400).json({
        message:`Type in mein se ek ho:${TYPES.join(', ')}`
    });
}
if(!isValidId(account_id)){
    return res.status(400).json({
        message:'Valid account_id required hai'
    });
}

const amt=Number(amount);
if(!Number.isFinite(amt) || amt<=0){
    return res.status(400).json({
        message:'Amount 0 se bada number hona chaiye'
    })
}
if(Math.round(amt*100)/100 !==amt){
    return res.status(400).json({
        message:'Amount mein max 2 decimal places allowed hain '
    });
}
 if (amt > 999999999999) {
    return res.status(400).json({ message: 'Amount bahut bada hai' });
  }

 const amountStr = amt.toFixed(2);
 
if (type === 'transfer') {
    if (!isValidId(to_account_id)) {
      return res.status(400).json({ message: 'Transfer ke liye to_account_id required hai' });
    }
    if (Number(account_id) === Number(to_account_id)) {
      return res.status(400).json({ message: 'Same account mein transfer nahi ho sakta' });
    }
  }

let cleanCategory = category ? String(category).trim() : null;
if(type==='expense'){
    cleanCategory=cleanCategory || 'Other';
    if(!EXPENSE_CATEGORIES.includes(cleanCategory)){
        return res.status(400).json({
            message:`Expense category in mein se ek ho : ${EXPENSE_CATEGORIES.join(', ')}`,

        });
    }
}

if (type === 'transfer') cleanCategory = null;
  if (cleanCategory && cleanCategory.length > 50) {
    return res.status(400).json({ message: 'Category 50 characters se chhoti honi chahiye' });
  }

if (transaction_date && !isValidDate(transaction_date)) {
    return res.status(400).json({ message: 'Date format YYYY-MM-DD hona chahiye' });
  }

// 2. Duplicate check: ye key pehle use hui hai?
  if (idempotencyKey) {
    const dup = await pool.query(
      'SELECT * FROM transactions WHERE user_id = $1 AND idempotency_key = $2',
      [req.user.id, idempotencyKey]
    );
    if (dup.rows.length > 0) {
      return res.status(200).json({ duplicate: true, transaction: dup.rows[0] });
    }
  }
  // 3. DB transaction shuru
  const client=await pool.connect();
  try{
    await client.query('BEGIN');

    // 3a. Account(s) lock karo + ownership check
    const ids = type === 'transfer'
      ? [Number(account_id), Number(to_account_id)]
      : [Number(account_id)];

    const locked = await client.query(
      `SELECT id, currency, status FROM accounts
       WHERE id = ANY($1::int[]) AND user_id = $2
       ORDER BY id
       FOR UPDATE`,
      [ids, req.user.id]
    );

    if (locked.rows.length !== ids.length) {
      throw new HttpError(404, 'Account nahi mila');
    }
    if (locked.rows.some((a) => a.status !== 'active')) {
      throw new HttpError(400, 'Closed account mein transaction nahi ho sakta');
    }
    if (type === 'transfer' && locked.rows[0].currency !== locked.rows[1].currency) {
      throw new HttpError(400, 'Alag currency ke accounts ke beech transfer abhi supported nahi hai');
    }
    
  }

}