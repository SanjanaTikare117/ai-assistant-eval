import gradio as gr
from app import get_client, ConversationMemory, chat

client = get_client()
memory = ConversationMemory()

def respond(user_message, history):
    if not user_message.strip():
        return history, ""
    reply = chat(client, memory, user_message)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})
    return history, ""

def clear_memory():
    memory.clear()
    return [], ""

with gr.Blocks(title="OSS Assistant (Qwen2.5)") as demo:
    gr.Markdown("## 🤖 OSS Personal Assistant\nPowered by **Qwen2.5-72B-Instruct** via Hugging Face")
    chatbot = gr.Chatbot(height=450)
    with gr.Row():
        msg = gr.Textbox(placeholder="Type a message…", scale=8, show_label=False)
        send_btn = gr.Button("Send", scale=1, variant="primary")
    clear_btn = gr.Button("🗑 Clear Memory", variant="secondary")

    send_btn.click(respond, [msg, chatbot], [chatbot, msg])
    msg.submit(respond, [msg, chatbot], [chatbot, msg])
    clear_btn.click(clear_memory, outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, theme=gr.themes.Soft())