#Library imports
import streamlit as st
import torch
import random
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

#Setup Streamlit page configuration
st.set_page_config(page_title="Jeovany Bellegarde CST 802 Microsoft Phi-2 LLM Chatbot", page_icon="🤖")

st.title("🤖 Microsoft Phi-2 LLM Phi-2 Chatbot")
st.markdown("Ask me anything! I'm running on the Microsoft Phi-2 model.")

#Sets random a seed for reproducibility
seed_value = 420
torch.manual_seed(seed_value)
torch.cuda.manual_seed_all(seed_value)
np.random.seed(seed_value)
random.seed(seed_value)
#Makes Pytorch behavior deterministic
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

#Makes sure PyTorch is set to use GPU(Cuda) if available, otherwise fallback to CPU
if torch.cuda.is_available():
    torch.set_default_device("cuda")
    device_info = "Using CUDA device."
else:
    torch.set_default_device("cpu")
    device_info = "Using CPU device."

#Use Streamlit's caching to load the model and tokenizer only once
#This ensure that the model remembers previous conversations and saves resources from reloading the model
@st.cache_resource
def load_model_and_tokenizer():
    with st.spinner(f"Loading Phi-2 model ({device_info})... This might take a moment!"):
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2",      #Model Name
            torch_dtype="auto",
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)
        #Set a Pad token ID. Randomly during some test the model would to repeat previous answer. This help prevent that
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


model, tokenizer = load_model_and_tokenizer()

#Chat History Management

#Stores the previous chat message
if "messages" not in st.session_state:
    st.session_state.messages = []

#This renders are the previous chat messages in the interface
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

#User Input and Model Generation

#Creates the chat box that the user types question into at the bottom
if prompt := st.chat_input("Ask me anything about AI or anything else..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    #Reconstruct the conversation history in Phi-2's expected format
    #Also ensure the users prompt doesn't exceed Phi-2 limit
    max_model_input_length = model.config.max_position_embeddings                      #Gets the model's max input token limit
    max_new_tokens_to_generate = 200                                                   #Max length of the models response
    max_context_for_history = max_model_input_length - max_new_tokens_to_generate - 5  #Buffer for safety

    conversation_history_tokens = []

    #Iterate through the messages in reverse order to build the history from newest to oldest
    #Keep the most recent conversation if it's getting to long
    for message in reversed(st.session_state.messages):
        role_prefix = ""
        if message["role"] == "user":
            role_prefix = "Question:"
        elif message["role"] == "assistant":
            role_prefix = "Answer:"

        turn_text_ids = tokenizer.encode(message['content'], add_special_tokens=False)
        prefix_ids = tokenizer.encode(role_prefix, add_special_tokens=False)
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)

        turn_total_ids = prefix_ids + turn_text_ids + newline_ids

        #Checks if the response would exceed the make length
        if sum(len(ids) for ids in conversation_history_tokens) + len(turn_total_ids) <= max_context_for_history:
            conversation_history_tokens.insert(0, turn_total_ids)
        else:
            break

    #Turn the list of list token ID into a single Token Id
    flat_history_ids = [token_id for sublist in conversation_history_tokens for token_id in sublist]
    #Turns the token ID into a string
    history_text = tokenizer.decode(flat_history_ids, skip_special_tokens=True)

    #Construct the final prompt string that will be sent to the model
    #Necessary so that the model can understand what's the question being asked
    current_prompt_for_model = history_text + f"Question:{prompt}\nAnswer:"

    #Model Interface

    #Displays a spinner while model is thinking
    with st.chat_message("assistant"):
        with st.spinner("Phi-2 is thinking..."):
            inputs = tokenizer(
                current_prompt_for_model,
                return_tensors="pt",
                return_attention_mask=True,         #Generates an attention mask for padded tokens
                truncation=True,                    #Make sure the input is truncated if exceeds max length
                max_length=max_model_input_length   #Sets the maximum length for the tokenizer's output
            ).to(model.device)                      #Make sure Tensors on the correct devices

            outputs = model.generate(
                **inputs,
                max_length=inputs.input_ids.shape[1] + max_new_tokens_to_generate,
                pad_token_id=tokenizer.pad_token_id,  #Specify the ID of Pad token
                eos_token_id=tokenizer.eos_token_id,  #Explicitly tell it to stop on EOS token
                do_sample=False,                      #Intentional keep false to prevent randomness for testing
                temperature=0.7,                      #Currently disabled while do_sample set to false
                no_repeat_ngram_size=3                #Prevent repeating sequences of 3 tokens
            )

            full_generated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

            response = full_generated_text[len(current_prompt_for_model):].strip()

            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})