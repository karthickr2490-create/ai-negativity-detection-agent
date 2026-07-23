const apiUrl =
  process.env.NEGATIVITY_AGENT_URL ||
  "http://localhost:8000/v1/analyze";

const headers = {
  "Content-Type": "application/json",
};

if (process.env.NEGATIVITY_AGENT_API_KEY) {
  headers["X-API-Key"] = process.env.NEGATIVITY_AGENT_API_KEY;
}

const payload = {
  conversation_id: "CONV-JS-001",
  messages: [
    {
      speaker: "Customer",
      message: "This service is completely unacceptable.",
    },
  ],
  warning_threshold: 40,
};

const response = await fetch(apiUrl, {
  method: "POST",
  headers,
  body: JSON.stringify(payload),
});

if (!response.ok) {
  throw new Error(`${response.status}: ${await response.text()}`);
}

console.log(await response.json());
