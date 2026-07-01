#!/usr/bin/env bash
# ==============================================================================
# VibeVoice Studio - One-Click Setup Script for Hostinger VPS (Ubuntu / Debian)
# ==============================================================================
set -e

echo "🚀 Starting VibeVoice Studio deployment on Hostinger VPS..."

# 1. Update system & install essential tools
echo "📦 Checking system dependencies..."
sudo apt-get update
sudo apt-get install -y git curl ufw nginx certbot python3-certbot-nginx
sudo systemctl enable --now nginx || true

# 2. Install Docker & Docker Compose if not present
if ! command -v docker &> /dev/null; then
    echo "🐳 Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh
    rm get-docker.sh
else
    echo "✅ Docker is already installed."
fi

# 3. Configure UFW Firewall
echo "🛡️ Configuring Firewall..."
sudo ufw allow 22/tcp    # SSH
sudo ufw allow 80/tcp    # HTTP
sudo ufw allow 443/tcp   # HTTPS
sudo ufw --force enable || true

# 4. Prepare data directories
echo "d📂 Creating data directories..."
mkdir -p ./data ./exports

# 5. Build and launch with Docker Compose
echo "🏗️ Building and starting VibeVoice Studio container..."
docker compose up -d --build

echo "=============================================================================="
echo "🎉 DEPLOYMENT SUCCESSFUL!"
echo "=============================================================================="
echo "Your app is now running locally on port 8000 inside Docker."
echo ""
echo "👉 NEXT STEPS FOR PRODUCTION DOMAIN & SSL:"
echo "1. Edit /etc/nginx/sites-available/vibevoice (or copy from deploy/nginx.conf):"
echo "   sudo cp deploy/nginx.conf /etc/nginx/sites-available/vibevoice"
echo "   sudo ln -sf /etc/nginx/sites-available/vibevoice /etc/nginx/sites-enabled/"
echo "   sudo rm -f /etc/nginx/sites-enabled/default"
echo "2. Test Nginx and restart service:"
echo "   sudo nginx -t && sudo systemctl restart nginx"
echo "3. Enable free SSL via Let's Encrypt (enter your email when prompted):"
echo "   sudo certbot --nginx -d yourdomain.com -d www.yourdomain.com"
echo "=============================================================================="

